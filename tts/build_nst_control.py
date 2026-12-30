"""Build a human-speech control set from the NST Danish 16 kHz TEST part (supplement_dk).

For every NST recording whose text is one of the TTS target words (single-word items), or
contains a target word (sentences), write a manifest row in the same format as the TTS
manifests (model,item_id,word,condition,rep,...,wav). The selected channel-1 wavs are copied
into <out>/nst/ so the usual tools work unchanged:

    transcribe.py --wav-dir <out>/nst ...        (fine-tuned recognisers)
    pr_run.py --manifests <out>/manifest.csv ...  (w2v2_espeak etc.)
    to_pr_format.py --manifests <out>/manifest.csv ...
    pr_score.py --words full_set/full_targets.csv ...

conditions: nst_word = the recording is just the target word
            nst_sent = the target word occurs inside a read sentence (scored with fitting alignment)

    python build_nst_control.py --csv data/nst/metadata_csv/supplement_dk.csv \
        --audio-root data/nst/supplement --words full_set/full_targets.csv \
        --out nst_control --project-root /work/ATDL_2/PP
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import pandas as pd

TOKEN = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).strip()


def index_wavs(root: Path) -> dict[str, Path]:
    idx = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(".wav"):
                idx.setdefault(f.lower(), Path(dp) / f)
    return idx


def candidates(r, fcol: str, channel: str) -> list[str]:
    """Possible on-disk names of one recording (the CSV names and the archive names differ)."""
    out = []
    fn = str(getattr(r, fcol, "") or "")
    if fn:
        out.append(fn)
        if "_" in fn:
            out.append(fn.split("_", 1)[1])            # drop '<session>_' prefix
    orig = Path(str(getattr(r, "file", "") or "")).name   # original name, e.g. ...-u0005001.wav
    if orig.lower().endswith(".wav"):
        stem = orig[:-4]
        out += [f"{stem}-{channel}.wav", f"{stem}_{channel}.wav", orig]
        sess = Path(str(getattr(r, "file", ""))).parent.name
        if sess:
            out += [f"{sess}_{stem}-{channel}.wav", f"{sess}_{orig}"]
    both = str(getattr(r, "filename_both_channels", "") or "")
    if both:
        out.append(both)
    return list(dict.fromkeys(c.lower() for c in out))


def copy_channel(src: Path, dst: Path, channel: str):
    """Copy a wav; a stereo file is reduced to the requested channel."""
    import soundfile as sf
    info = sf.info(str(src))
    if info.channels == 1:
        shutil.copy2(src, dst)
        return
    x, sr = sf.read(str(src), always_2d=True)
    sf.write(str(dst), x[:, int(channel) - 1], sr, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="NST metadata CSV (supplement_dk.csv = test part)")
    ap.add_argument("--audio-root", required=True, help="folder where the NST audio archive was extracted")
    ap.add_argument("--words", required=True, help="full_set/full_targets.csv (item_id, word, ...)")
    ap.add_argument("--out", default="nst_control")
    ap.add_argument("--project-root", default=".", help="wav paths in the manifest are relative to this")
    ap.add_argument("--channel", default="1", choices=["1", "2"])
    ap.add_argument("--max-sent-per-word", type=int, default=5, help="cap on sentence occurrences per word")
    ap.add_argument("--no-sentences", action="store_true", help="only single-word recordings")
    args = ap.parse_args()

    d = pd.read_csv(args.csv, low_memory=False)
    fcol = f"filename_channel_{args.channel}"
    need = ["Speaker_ID", "text", "type", fcol]
    miss = [c for c in need if c not in d.columns]
    if miss:
        sys.exit(f"columns {miss} not in {args.csv}")
    n0 = len(d)
    d = d[d[fcol].astype(str).str.endswith(".wav") & d["text"].notna()].copy()
    d["text"] = d["text"].map(norm)
    d = d[~d["text"].str.startswith("(")]                 # '( ... tavshed ... )' = silence prompts
    print(f"{n0} rows, {len(d)} usable recordings, {d['Speaker_ID'].nunique()} speakers")

    w = pd.read_csv(args.words)
    w["word"] = w["word"].map(norm)
    first = w.drop_duplicates("word")[["item_id", "word"]]
    exact = dict(zip(first["word"], first["item_id"]))
    low = collections.defaultdict(set)
    for word, iid in exact.items():
        low[word.lower()].add(iid)
    low_unique = {k: next(iter(v)) for k, v in low.items() if len(v) == 1}
    inv = {v: k for k, v in exact.items()}

    def lookup(tok: str):
        if tok in exact:
            return exact[tok]
        return low_unique.get(tok.lower())

    rows, per_word_sent = [], collections.Counter()
    for r in d.itertuples(index=False):
        text = getattr(r, "text")
        stripped = text.strip(" .,!?;:\"'")
        iid = lookup(stripped) if " " not in stripped else None
        if iid is not None:
            rows.append(("nst_word", iid, r))
            continue
        if args.no_sentences:
            continue
        for tok in dict.fromkeys(TOKEN.findall(text)):
            iid = lookup(tok)
            if iid is not None and per_word_sent[iid] < args.max_sent_per_word:
                per_word_sent[iid] += 1
                rows.append(("nst_sent", iid, r))
    if not rows:
        sys.exit("no NST recording matches a target word")

    print("indexing audio ...", flush=True)
    wavs = index_wavs(Path(args.audio_root))
    print(f"  {len(wavs)} wav files under {args.audio_root}")
    out = Path(args.out)
    (out / "nst").mkdir(parents=True, exist_ok=True)
    root = Path(args.project_root).resolve()
    rep = collections.Counter()
    man, missing, miss_examples = [], 0, []
    for cond, iid, r in rows:
        fn = getattr(r, fcol)
        src = next((wavs[c] for c in candidates(r, fcol, args.channel) if c in wavs), None)
        if src is None:
            missing += 1
            if len(miss_examples) < 3:
                miss_examples.append(candidates(r, fcol, args.channel))
            continue
        dst = out / "nst" / fn
        if not dst.exists():
            copy_channel(src, dst, args.channel)
        k = rep[(cond, iid)]
        rep[(cond, iid)] += 1
        try:
            rel = dst.resolve().relative_to(root)
        except ValueError:
            rel = dst.resolve()
        man.append(dict(model="nst", item_id=iid, word=inv[iid], condition=cond, rep=k, seed="",
                        text=getattr(r, "text"), wav=str(rel), sr=16000, duration_s="", gen_seconds="",
                        speaker=getattr(r, "Speaker_ID"), region=getattr(r, "Region_of_Dialect", ""),
                        sex=getattr(r, "Sex", ""), nst_type=getattr(r, "type")))
    if missing:
        print(f"WARNING: {missing} of {len(rows)} selected recordings not found under {args.audio_root}")
        print("  names tried, e.g.:", miss_examples)
        print("  names on disk, e.g.:", [p.name for p in list(wavs.values())[:5]])
    if not man:
        sys.exit("no selected recording was found on disk - compare the two name lists above")
    m = pd.DataFrame(man)
    m.to_csv(out / "manifest.csv", index=False)
    print(f"\nwrote {out / 'manifest.csv'}: {len(m)} rows, {m['wav'].nunique()} wav files copied to {out / 'nst'}")
    print(m.groupby("condition").agg(rows=("wav", "size"), words=("item_id", "nunique"),
                                     speakers=("speaker", "nunique")).to_string())
    print("\nmost frequent single-word targets:", m[m.condition == "nst_word"]["word"].value_counts().head(15).to_dict())


if __name__ == "__main__":
    main()
