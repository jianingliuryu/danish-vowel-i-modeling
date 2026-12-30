"""Evaluate a fine-tuned phone recogniser on a manifest (any CSV with columns path, phones).

    python evaluate.py --model-dir runs/roest_full/best --manifest data/test.csv \
        --out-dir eval/roest_full_test --focus-phones i iː e eː ɛ ɛː

Writes predictions.csv, summary.json, phone_stats.csv, confusion.csv and focus_report.txt.
Word separators '|' are ignored when scoring.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import unicodedata
from pathlib import Path

import torch

from common import align, join_length, read_manifest, strip_sep, write_manifest
from ctc_infer import load_finetuned, pick_amp, predict

INS, DEL = "<ins>", "<del>"


def unlen(p: str) -> str:
    return p.replace("ː", "").replace("ˑ", "") or p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--focus-phones", nargs="*", default=[], help="phones to report in detail")
    ap.add_argument("--ignore-length", action="store_true",
                    help="score vowel quality only: remove length marks ː ˑ from reference and prediction")
    ap.add_argument("--batch-seconds", type=float, default=200.0)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, meta = load_finetuned(args.model_dir, device)
    rows = read_manifest(args.manifest)
    preds = predict(model, vocab, meta, [r["path"] for r in rows], device, args.batch_seconds,
                    pick_amp(args.precision, device))

    conf = collections.Counter()               # (ref, hyp) -> count
    err = collections.defaultdict(lambda: [0, 0])   # group -> [errors, ref_len]
    ops = collections.Counter()
    pred_rows = []
    for r, p in zip(rows, preds):
        # length tokens are re-attached ('i ː' -> 'iː') so long vowels are scored as units
        ref, hyp = join_length(strip_sep(r["phones"].split())), join_length(strip_sep(p["phones"]))
        if args.ignore_length:
            ref, hyp = [unlen(x) for x in ref], [unlen(x) for x in hyp]
        pairs = align(ref, hyp)
        e = 0
        for a, b in pairs:
            conf[(a or INS, b or DEL)] += 1
            if a != b:
                e += 1
                ops["sub" if a and b else "del" if a else "ins"] += 1
        for g in ("all", f"type={r.get('type', '-')}", f"corpus={r.get('corpus', '-')}", f"speaker={r.get('speaker', '-')}"):
            err[g][0] += e
            err[g][1] += len(ref)
        pred_rows.append({"id": r.get("id", Path(r["path"]).stem), "type": r.get("type", ""),
                          "speaker": r.get("speaker", ""), "ref": " ".join(ref), "hyp": " ".join(hyp),
                          "errors": e, "ref_len": len(ref), "per": f"{e / max(1, len(ref)):.4f}",
                          "conf": f"{p['conf']:.3f}"})
    write_manifest(out / "predictions.csv", pred_rows)

    summary = {"n_segments": len(rows),
               "PER": {g: round(v[0] / v[1], 4) for g, v in sorted(err.items()) if v[1]},
               "ref_phones": err["all"][1], "substitutions": ops["sub"], "deletions": ops["del"],
               "insertions": ops["ins"], "model_dir": args.model_dir, "manifest": args.manifest}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    refs = sorted({a for a, _ in conf if a != INS}, key=lambda x: -sum(c for (a, _), c in conf.items() if a == x))
    hyps = sorted({b for _, b in conf if b != DEL}, key=lambda x: -sum(c for (_, b), c in conf.items() if b == x))
    with open(out / "phone_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phone", "ref_count", "correct", "recall", "hyp_count", "precision", "top_confusions"])
        for ph in refs:
            n_ref = sum(c for (a, _), c in conf.items() if a == ph)
            n_hyp = sum(c for (_, b), c in conf.items() if b == ph)
            ok = conf[(ph, ph)]
            top = sorted(((b, c) for (a, b), c in conf.items() if a == ph and b != ph), key=lambda x: -x[1])[:4]
            w.writerow([ph, n_ref, ok, f"{ok / n_ref:.3f}" if n_ref else "", n_hyp,
                        f"{ok / n_hyp:.3f}" if n_hyp else "", " ".join(f"{b}:{c}" for b, c in top)])
    with open(out / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ref\\hyp"] + hyps + [DEL])
        for a in refs + [INS]:
            w.writerow([a] + [conf[(a, b)] for b in hyps + [DEL]])

    lines = [f"PER all: {summary['PER'].get('all')}  "
             f"(sub {ops['sub']}, del {ops['del']}, ins {ops['ins']}, ref phones {err['all'][1]})"]
    for g, v in summary["PER"].items():
        if g.startswith(("type=", "corpus=")):
            lines.append(f"PER {g}: {v}")
    if args.focus_phones:
        focus = list(dict.fromkeys(unicodedata.normalize("NFD", p) for p in args.focus_phones))
        if args.ignore_length:
            focus = list(dict.fromkeys(unlen(p) for p in focus))
        lines.append("\nFocus phones (rows = reference, what the model output):")
        for ph in focus:
            n = sum(c for (a, _), c in conf.items() if a == ph)
            if not n:
                lines.append(f"  {ph}: not in reference")
                continue
            dist = sorted(((b, c) for (a, b), c in conf.items() if a == ph), key=lambda x: -x[1])
            lines.append(f"  {ph}: n={n} recall={conf[(ph, ph)] / n:.3f}  -> "
                         + ", ".join(f"{b} {c / n:.1%}" for b, c in dist[:6]))
        lines.append("\nFocus-phone sub-matrix (counts):")
        lines.append("ref\\hyp\t" + "\t".join(focus) + "\tother")
        for a in focus:
            row = [conf[(a, b)] for b in focus]
            other = sum(c for (x, b), c in conf.items() if x == a and b not in focus)
            lines.append(a + "\t" + "\t".join(map(str, row)) + f"\t{other}")
    (out / "focus_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nfiles in {out}")


if __name__ == "__main__":
    main()
