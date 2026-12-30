"""
pr_run.py - run one phone recognizer over the TTS wavs and save its IPA output.

Reads only the TTS manifests (word, condition, wav path) -> no gold labels here.
One CSV per recognizer, so each recognizer can run in its own environment.

Recognizers
  w2v2_espeak  facebook/wav2vec2-xlsr-53-espeak-cv-ft   (transformers)
  allosaurus   Allosaurus universal recognizer, lang 'dan' (pip install allosaurus)
  zipa         ZIPA-CR-NS large, ONNX                     (onnxruntime + lhotse)
  powsm        espnet/powsm, phone-recognition task       (espnet + espnet_model_zoo)

Usage (from the project folder):
  python pr_run.py --recognizer w2v2_espeak --manifests wavs/*/manifest.csv --out pr/w2v2_espeak.csv
Re-running continues where it stopped (finished wavs are skipped).
"""
import argparse, glob, os, tempfile, time

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000


def load_16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


# ------------------------------------------------------------------ backends
class W2V2Espeak:
    repo = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"

    def __init__(self, device, **_):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer
        self.torch, self.device = torch, device
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(self.repo)
        # do_phonemize=False: we only decode, so the phonemizer/espeak backend is not needed
        self.tok = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(self.repo, do_phonemize=False)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.repo).to(device).float().eval()
        self.info = dict(repo=self.repo)

    def __call__(self, path):
        x = load_16k(path)
        inp = self.fe(x, sampling_rate=SR, return_tensors="pt").input_values.to(self.device)
        with self.torch.inference_mode():
            ids = self.model(inp).logits.argmax(-1)[0].cpu()
        return self.tok.decode(ids)


class Allosaurus:
    def __init__(self, device, lang="dan", **_):
        from allosaurus.app import read_recognizer
        self.rec = read_recognizer()
        self.lang = lang
        self.tmpdir = tempfile.mkdtemp(prefix="allo_")
        self.info = dict(repo="allosaurus latest", lang=lang)

    def __call__(self, path):
        tmp = os.path.join(self.tmpdir, "in16k.wav")       # allosaurus reads a 16 kHz file itself
        sf.write(tmp, load_16k(path), SR)
        return self.rec.recognize(tmp, self.lang)


class Zipa:
    """ONNX CTC inference, same feature setup and greedy decoding as the ZIPA repo
    (github.com/lingjzhu/zipa, inference/inference.py + utils.py)."""
    repo = "anyspeech/zipa-large-crctc-ns-800k"

    def __init__(self, device, zipa_repo=None, zipa_file="model.onnx", **_):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from lhotse.features.kaldi.extractors import Fbank, FbankConfig
        import torch
        self.torch = torch
        repo = zipa_repo or self.repo
        model_path = hf_hub_download(repo, zipa_file)
        tok_path = hf_hub_download(repo, "tokens.txt")
        self.vocab = {}
        with open(tok_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if parts:
                    self.vocab[int(parts[1]) if len(parts) > 1 else len(self.vocab)] = parts[0]
        self.extractor = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.info = dict(repo=repo, file=zipa_file)

    def __call__(self, path):
        audio = self.torch.from_numpy(load_16k(path)).float().unsqueeze(0)
        feats = self.extractor.extract_batch([audio], sampling_rate=SR)
        feat = feats[0].unsqueeze(0).numpy()
        lens = np.array([feat.shape[1]], dtype=np.int64)
        logp = self.sess.run(None, {"x": feat, "x_lens": lens})[0][0]
        out, prev = [], -1
        for idx in logp.argmax(-1):                      # greedy CTC, blank id 0
            if idx != 0 and idx != prev:
                out.append(self.vocab.get(int(idx), ""))
            prev = idx
        return " ".join(out)


class Powsm:
    repo = "espnet/powsm"

    def __init__(self, device, lang="<dan>", **_):
        from espnet2.bin.s2t_inference import Speech2Text
        try:
            self.s2t = Speech2Text.from_pretrained(self.repo, device=device, lang_sym=lang, task_sym="<pr>")
        except Exception as e:                           # Danish token missing -> unseen-language token
            print(f"lang_sym {lang} not accepted ({e}); falling back to <unk>")
            lang = "<unk>"
            self.s2t = Speech2Text.from_pretrained(self.repo, device=device, lang_sym=lang, task_sym="<pr>")
        self.info = dict(repo=self.repo, lang=lang)

    def __call__(self, path):
        x = load_16k(path)[: 20 * SR]                    # model card: 16 kHz, pad/truncate to 20 s
        x = np.pad(x, (0, 20 * SR - len(x)))
        pred = self.s2t(x, text_prev="<na>")[0][0]
        if "<notimestamps>" in pred:
            pred = pred.split("<notimestamps>")[1]
        return pred.replace("/", " ").strip()


BACKENDS = {"w2v2_espeak": W2V2Espeak, "allosaurus": Allosaurus, "zipa": Zipa, "powsm": Powsm}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recognizer", required=True, choices=list(BACKENDS))
    ap.add_argument("--manifests", nargs="+", required=True, help="e.g. wavs/*/manifest.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=None,
                    help="comma-separated subset, e.g. iso,carrier (default: every condition in the manifest)")
    ap.add_argument("--limit", type=int, default=None, help="only N files (quick test)")
    ap.add_argument("--lang", default=None, help="allosaurus: dan (default); powsm: <dan> (default)")
    args = ap.parse_args()

    paths = sorted({p for m in args.manifests for p in glob.glob(m)})
    man = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if args.conditions:
        man = man[man.condition.isin(args.conditions.split(","))]
    if man.empty:
        raise SystemExit(f"no files to run - check the manifest(s): {paths}")
    if args.limit:
        man = man.head(args.limit)

    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out).wav)
    todo = man[~man.wav.isin(done)]
    print(f"{len(man)} files, {len(done)} already done, {len(todo)} to run")
    if todo.empty:
        return

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    kw = {"lang": args.lang} if args.lang else {}
    rec = BACKENDS[args.recognizer](device, **kw)
    print("loaded", args.recognizer, rec.info, "on", device)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows, header = [], not os.path.exists(args.out)
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        t0 = time.time()
        try:
            phones, status = rec(r.wav), "ok"
        except Exception as e:
            phones, status = "", f"error: {type(e).__name__}: {e}"
        rows.append(dict(recognizer=args.recognizer, tts_model=r.model, item_id=r.item_id, word=r.word,
                         condition=r.condition, rep=r.rep, wav=r.wav, phones=phones, status=status,
                         seconds=round(time.time() - t0, 2)))
        if k == 1 or k % 100 == 0 or k == len(todo):
            pd.DataFrame(rows).to_csv(args.out, mode="a", header=header, index=False)
            header, rows = False, []
            print(f"{k}/{len(todo)}  e.g. {r.word!r} -> {phones!r}", flush=True)


if __name__ == "__main__":
    main()
