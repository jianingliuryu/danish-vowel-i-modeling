"""List the NST training audio (channel 1, 16 kHz) for self-supervised pretraining.

    python make_pretrain_list.py --csv data/nst/metadata_csv/NST_dk.csv \
        --audio-root data/nst/train_audio --out data/nst/pretrain_list.csv

Only audio is used (no transcriptions, no pronunciations). Rows with broken metadata,
22 kHz recordings and very short / very long files are skipped.
Output CSV: path, dur, speaker
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import soundfile as sf


def info(p):
    try:
        i = sf.info(p)
        return p, i.frames / i.samplerate, i.samplerate, i.channels
    except Exception:  # noqa: BLE001
        return p, -1.0, 0, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="NST_dk.csv (training part metadata)")
    ap.add_argument("--audio-root", required=True, help="where lydfiler_16_1.tar.gz was extracted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--channel", default="1", choices=["1", "2"])
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    d = pd.read_csv(args.csv, low_memory=False)
    fcol = f"filename_channel_{args.channel}"
    n0 = len(d)
    d = d[d[fcol].astype(str).str.endswith(".wav")]
    if "Frequency" in d:
        d = d[pd.to_numeric(d["Frequency"], errors="coerce") == 16000]
    want = {str(f).lower(): str(s) for f, s in zip(d[fcol], d["Speaker_ID"])}
    print(f"{n0} metadata rows, {len(want)} channel-{args.channel} 16 kHz recordings listed")

    paths = []
    for dp, _, fs in os.walk(args.audio_root):
        for f in fs:
            if f.lower() in want:
                paths.append(os.path.join(dp, f))
    print(f"{len(paths)} of them found under {args.audio_root}", flush=True)
    with Pool(args.workers) as pool:
        res = pool.map(info, paths, chunksize=256)
    rows = [dict(path=str(Path(p).resolve()), dur=round(dur, 3), speaker=want[Path(p).name.lower()])
            for p, dur, sr, ch in res if sr == 16000 and ch == 1 and args.min_dur <= dur <= args.max_dur]
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} files, {out['dur'].sum() / 3600:.1f} h, {out['speaker'].nunique()} speakers "
          f"(skipped {len(res) - len(out)}: unreadable, not 16 kHz mono, or outside {args.min_dur}-{args.max_dur} s)")


if __name__ == "__main__":
    main()
