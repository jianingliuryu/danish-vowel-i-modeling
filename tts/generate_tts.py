"""
Synthesize the pilot words with any model from models.py.

Reads ONLY tts_input.csv (item_id, word) - no gold labels on this side.

Two conditions per word:
  iso     : the bare word, e.g. "liste."
  carrier : fixed frame without any <i>, e.g. "Han sagde liste to gange."
Each (word, condition) is generated N_REPS times with different seeds.

Usage:
  python generate_tts.py --model roest500      --voice_prompt danish_ref.wav --reps 3
  python generate_tts.py --model chatterbox_v2 --voice_prompt danish_ref.wav --reps 3
Output goes to <out_root>/<model>/ . Re-running skips files that already exist.
Large runs: --shard 0/4 ... --shard 3/4 in four processes, one per GPU
(CUDA_VISIBLE_DEVICES=0 ... 3); each shard writes its own manifest_<k>of<n>.csv.
Use the SAME --voice_prompt for every model.
"""
import argparse, json, os, platform, time

import pandas as pd
import torch
import soundfile as sf

from models import MODEL_REGISTRY, load_tts_model

CARRIER = "Han sagde {w} to gange."          # contains no orthographic <i>

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
ap.add_argument("--input", default="tts_input.csv")
ap.add_argument("--out_root", default="wavs")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--conditions", default="iso,carrier")
ap.add_argument("--voice_prompt", default=None, help="Danish reference wav (>=10 s), same for all models")
ap.add_argument("--base_seed", type=int, default=1000)
ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch (CPU runs)")
ap.add_argument("--limit", type=int, default=None, help="only the first N words (quick timing test)")
ap.add_argument("--shard", default=None, help="k/n: run only every n-th word starting at k (one shard per GPU)")
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

model = load_tts_model(args.model)
out_dir = os.path.join(args.out_root, args.model)
os.makedirs(out_dir, exist_ok=True)

items = pd.read_csv(args.input)
if args.shard:
    k, n = map(int, args.shard.split("/"))
    items = items.iloc[k::n]
if args.limit:
    items = items.head(args.limit)
manifest_name = f"manifest_{args.shard.replace('/', 'of')}.csv" if args.shard else "manifest.csv"
rows = []
used, dropped = model.resolve_params(args.voice_prompt)   # logged even if all wavs already exist
for _, it in items.iterrows():
    for cond in args.conditions.split(","):
        text = f"{it.word}." if cond == "iso" else CARRIER.format(w=it.word)
        for rep in range(args.reps):
            seed = args.base_seed + rep            # seeds held constant across words and models
            wav_path = os.path.join(out_dir, f"{it.item_id}_{cond}_r{rep}.wav")
            gen_s = None
            if not os.path.exists(wav_path):
                t_start = time.time()
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                out = model.generate(text, audio_prompt_path=args.voice_prompt)
                sf.write(wav_path, out.waveform.T.numpy(), out.sample_rate)   # [samples, channels]
                gen_s = round(time.time() - t_start, 2)
            info = sf.info(wav_path)              # avoids torchaudio I/O (moved to torchcodec in 2.9)
            rows.append(dict(model=args.model, item_id=it.item_id, word=it.word, condition=cond,
                             rep=rep, seed=seed, text=text, wav=wav_path, sr=info.samplerate,
                             duration_s=round(info.frames / info.samplerate, 3), gen_seconds=gen_s))
    print(it.item_id, it.word, "done", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(out_dir, manifest_name), index=False)
with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
    json.dump(dict(model=args.model, **{k: v for k, v in MODEL_REGISTRY[args.model].items()
                                        if k != "generation_config"},
                   carrier=CARRIER, voice_prompt=args.voice_prompt, reps=args.reps,
                   base_seed=args.base_seed, torch=torch.__version__,
                   python=platform.python_version(),
                   used_params=used, dropped_params=dropped),
              f, indent=2, ensure_ascii=False, default=str)
print("wrote", len(rows), "rows to", manifest_name)
m = pd.DataFrame(rows).dropna(subset=["gen_seconds"])
if len(m):
    per = m.gen_seconds.mean()
    full = len(items) * len(args.conditions.split(",")) * args.reps
    print(f"mean {per:.1f} s per file -> full run ({full} files) ~ {per * full / 3600:.1f} h")
