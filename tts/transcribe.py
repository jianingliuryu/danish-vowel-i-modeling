"""Transcribe TTS output (any sample rate) into IPA phones with a fine-tuned recogniser.

    python transcribe.py --model-dir runs/roest_full/best --wav-dir tts_out/roest500 \
        --out transcriptions/roest500.csv

Or pass --list words.csv with columns 'path' (and optionally 'word') instead of --wav-dir.
Output CSV: file, word, phones (space separated), ipa (joined), conf (mean max posterior of
non-blank frames; low values = recogniser unsure), dur.
--save-logprobs DIR also stores the frame-level log-posteriors (.npy, frames x vocab) per file,
which lets you compare e.g. the probability of [i] vs [e] at the target position later.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common import TARGET_SR, load_audio, read_manifest, write_manifest
from ctc_infer import load_finetuned, pick_amp, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav-dir")
    src.add_argument("--list", help="CSV with column path (and optional word)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-logprobs", help="directory for per-file log-posterior .npy files")
    ap.add_argument("--chunk", type=int, default=500, help="files loaded into memory at a time")
    ap.add_argument("--batch-seconds", type=float, default=200.0)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    args = ap.parse_args()

    if args.wav_dir:
        items = [{"path": str(p), "word": p.stem} for p in sorted(Path(args.wav_dir).rglob("*.wav"))]
    else:
        items = [{"path": r["path"], "word": r.get("word", Path(r["path"]).stem)} for r in read_manifest(args.list)]
    if not items:
        raise SystemExit("no wav files found")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, meta = load_finetuned(args.model_dir, device)
    amp = pick_amp(args.precision, device)
    lp_dir = Path(args.save_logprobs) if args.save_logprobs else None
    if lp_dir:
        lp_dir.mkdir(parents=True, exist_ok=True)
        vocab.save(lp_dir / "vocab.json")

    out_rows = []
    for s in range(0, len(items), args.chunk):
        part = items[s: s + args.chunk]
        waves = [load_audio(it["path"], TARGET_SR) for it in part]
        preds = predict(model, vocab, meta, waves, device, args.batch_seconds, amp, return_logprobs=bool(lp_dir))
        for it, w, p in zip(part, waves, preds):
            out_rows.append({"file": it["path"], "word": it["word"], "phones": " ".join(p["phones"]),
                             "ipa": "".join(ph if ph != "|" else " " for ph in p["phones"]),
                             "conf": f"{p['conf']:.3f}", "dur": f"{len(w) / TARGET_SR:.3f}"})
            if lp_dir:
                np.save(lp_dir / f"{Path(it['path']).stem}.npy", p["logprobs"].astype(np.float16))
        print(f"  {min(s + args.chunk, len(items))}/{len(items)} files", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args.out, out_rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
