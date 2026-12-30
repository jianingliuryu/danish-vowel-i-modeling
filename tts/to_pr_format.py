"""Convert transcribe.py output into the pr_run.py result format used in /work/ATDL_2/PP/pr_full:

    recognizer,tts_model,item_id,word,condition,rep,wav,phones,status,seconds

so pr_score.py / score_exceptions.py can read the fine-tuned recogniser like any other.

    python to_pr_format.py --transcriptions transcriptions/*.csv \
        --manifests /work/ATDL_2/PP/wavs_full/*/manifest_*.csv \
        --out-dir /work/ATDL_2/PP/pr_full --recognizer danpass_roest

Writes one file per TTS model: <out-dir>/<tts_model>_<recognizer>.csv
Phone format (adjustable): length re-attached to the vowel ('i ː' -> 'iː'),
stød re-attached to the preceding phone ('i ˀ' -> 'iˀ'), word separators removed.
Extra columns at the end: phones_words (with | between words), conf.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

LENGTH, STOD, SEP = "ː", "ˀ", "|"


def format_phones(raw: str, stod: str, length: str, keep_sep: bool) -> str:
    out: list[str] = []
    for p in str(raw).split():
        if p == SEP:
            if keep_sep and out and out[-1] != SEP:
                out.append(SEP)
            continue
        if p == LENGTH:
            if length == "attach" and out and out[-1] != SEP:
                # keep ː before a stød already attached: 'iˀ' + ː -> 'iːˀ'
                out[-1] = out[-1].replace(STOD, "") + LENGTH + (STOD if STOD in out[-1] else "")
            elif length == "split":
                out.append(p)
            continue
        if p == STOD:
            if stod == "attach" and out and out[-1] != SEP:
                out[-1] += STOD
            elif stod == "split":
                out.append(p)
            continue
        out.append(p)
    while out and out[-1] == SEP:
        out.pop()
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcriptions", nargs="+", required=True, help="CSV files written by transcribe.py")
    ap.add_argument("--manifests", nargs="+", required=True, help="TTS manifest CSVs (wavs_full/*/manifest_*.csv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--recognizer", default="danpass_roest")
    ap.add_argument("--stod", choices=["attach", "split", "drop"], default="attach")
    ap.add_argument("--length", choices=["attach", "split", "drop"], default="attach")
    args = ap.parse_args()

    man_paths = sorted({p for pat in args.manifests for p in glob.glob(pat)})
    tr_paths = sorted({p for pat in args.transcriptions for p in glob.glob(pat)})
    if not man_paths or not tr_paths:
        raise SystemExit(f"found {len(man_paths)} manifests and {len(tr_paths)} transcription files")
    man = pd.concat([pd.read_csv(p) for p in man_paths], ignore_index=True)
    man["_key"] = man["model"].astype(str) + "/" + man["wav"].map(lambda w: Path(str(w)).name)

    tr = pd.concat([pd.read_csv(p, keep_default_na=False) for p in tr_paths], ignore_index=True)
    tr["_key"] = tr["file"].map(lambda f: f"{Path(f).parent.name}/{Path(f).name}")
    tr = tr.drop_duplicates("_key", keep="last").set_index("_key")

    missing = man[~man["_key"].isin(tr.index)]
    if len(missing):
        print(f"WARNING: {len(missing)} manifest rows have no transcription, e.g. {missing['_key'].head(3).tolist()}")
    extra = set(tr.index) - set(man["_key"])
    if extra:
        print(f"note: {len(extra)} transcribed files are not in any manifest (ignored)")

    m = man[man["_key"].isin(tr.index)].copy()
    raw = tr.loc[m["_key"], "phones"].astype(str).values
    m["phones"] = [format_phones(r, args.stod, args.length, keep_sep=False) for r in raw]
    m["phones_words"] = [format_phones(r, args.stod, args.length, keep_sep=True) for r in raw]
    m["conf"] = tr.loc[m["_key"], "conf"].values
    m["status"] = ["ok" if p else "empty" for p in m["phones"]]
    m["seconds"] = ""
    m["recognizer"] = args.recognizer
    m = m.rename(columns={"model": "tts_model"})
    cols = ["recognizer", "tts_model", "item_id", "word", "condition", "rep", "wav", "phones", "status",
            "seconds", "phones_words", "conf"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for tts, g in m.groupby("tts_model"):
        path = out_dir / f"{tts}_{args.recognizer}.csv"
        g[cols].sort_values(["item_id", "condition", "rep"]).to_csv(path, index=False)
        print(f"wrote {path}: {len(g)} rows ({(g['status'] != 'ok').sum()} empty)")


if __name__ == "__main__":
    main()
