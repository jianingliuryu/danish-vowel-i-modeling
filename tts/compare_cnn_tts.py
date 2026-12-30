"""Do the TTS model and the CNN (grapheme-to-phoneme) model fail on the SAME minor words?

For every measurable MINOR target (same definition as analyze_majority.py), matched to the CNN
cross-validation output (03_all_predictions_with_consistency.csv) through source_id:
    CNN towards-major : the CNN predicted the context's major value (out-of-fold prediction)
    TTS pulled        : the recogniser heard the context's major value in the TTS audio
and test whether TTS pull is more frequent on words where the CNN also went towards the major
value (2x2 table, odds ratio, one-sided Fisher exact test), per recogniser and TTS model.

Run from /work/ATDL_2/PP:
    python danpass_phone_recognizer/compare_cnn_tts.py \
        --cnn data/03_all_predictions_with_consistency.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_majority import leftclass_right3, make_label_fn, nth_i_index  # noqa: E402

pd.set_option("display.width", 230)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cnn", required=True, help="CNN out-of-fold predictions (03_all_predictions_with_consistency.csv)")
    ap.add_argument("--lexicon", default="data/lexicon/final_labeled_dataset.csv")
    ap.add_argument("--targets", default="full_set/full_targets.csv")
    ap.add_argument("--tts", default="pr_full/benchmark_compare3/file_scores.csv")
    ap.add_argument("--min-types", type=int, default=5)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--stress", choices=["stressed", "all"], default="stressed")
    ap.add_argument("--out", default="pr_full/cnn_vs_tts_minor_words.csv")
    args = ap.parse_args()
    lab = make_label_fn("full", merge_ih=False)
    meas = make_label_fn("quality", merge_ih=True)

    # major values per context, exactly as in analyze_majority.py
    lex = pd.read_csv(args.lexicon, low_memory=False).dropna(subset=["word", "i_index", "gold_label"])
    lex["i_index"] = pd.to_numeric(lex["i_index"], errors="coerce")
    lex = lex.dropna(subset=["i_index"]).copy()
    lex["i_index"] = lex["i_index"].astype(int)
    lex["word"] = lex["word"].astype(str)
    lex["ctx"] = [leftclass_right3(w, i) for w, i in zip(lex["word"], lex["i_index"])]
    lex["lab"] = lex["gold_label"].map(lab)
    types = lex.assign(w=lex["word"].str.casefold()).drop_duplicates(["w", "i_index", "lab"])
    dist = types.groupby(["ctx", "lab"]).size().rename("n").reset_index()
    dist["tot"] = dist.groupby("ctx")["n"].transform("sum")
    dist = dist.sort_values(["ctx", "n"], ascending=[True, False])
    dist["rank"] = dist.groupby("ctx").cumcount()
    first = dist[dist["rank"] == 0].set_index("ctx")
    second = dist[dist["rank"] == 1].set_index("ctx")["n"].reindex(first.index).fillna(-1)
    ok = first[(first["tot"] >= args.min_types) & (first["n"] > second) & (first["n"] / first["tot"] > args.min_share)]
    major = ok["lab"]

    # TTS targets -> context
    t = pd.read_csv(args.targets, low_memory=False)
    src_idx = dict(zip(lex["source_id"].astype(str), lex["i_index"])) if "source_id" in lex else {}
    t["i_index"] = [src_idx.get(str(sid), nth_i_index(str(w), int(o or 1)))
                    for sid, w, o in zip(t.get("source_id", [""] * len(t)), t["word"], t["occ"])]
    t = t.dropna(subset=["i_index"])
    t["ctx"] = [leftclass_right3(str(w), int(i)) for w, i in zip(t["word"], t["i_index"])]
    for k in ("occ", "variant"):
        t[k] = pd.to_numeric(t[k], errors="coerce").fillna(0).astype(int)
    info = (t[["item_id", "occ", "variant", "ctx", "word", "source_id"]].rename(columns={"word": "tword"})
            .drop_duplicates(["item_id", "occ", "variant"]))

    s = pd.read_csv(args.tts, keep_default_na=False, low_memory=False)
    s["target_err"] = pd.to_numeric(s["target_err"], errors="coerce")
    s = s[s["target_err"].notna()].copy()
    if args.stress == "stressed":
        s = s[s["stress"].astype(str) == "stressed"]
    for k in ("occ", "variant"):
        s[k] = pd.to_numeric(s[k], errors="coerce").fillna(0).astype(int)
    s = s.merge(info, on=["item_id", "occ", "variant"], how="inner")
    s = s[s["ctx"].isin(major.index)].copy()
    s["gdef"] = s["gold_label"].map(lab)
    s["major_def"] = s["ctx"].map(major)
    s["gl"], s["hl"], s["major"] = s["gold_label"].map(meas), s["target_hyp"].map(meas), s["major_def"].map(meas)
    s = s[(s["gdef"] != s["major_def"]) & (s["gl"] != s["major"])].copy()      # measurable minor targets
    s["tts_pulled"] = s["hl"] == s["major"]
    s["word"] = s["tword"]
    s["wkey"] = s["word"].astype(str).str.casefold()

    # CNN out-of-fold predictions, one row per target (matched through source_id)
    c = pd.read_csv(args.cnn, low_memory=False).drop_duplicates("source_id")
    c = c.assign(source_id=c["source_id"].astype(str), cnn_gold=c["gold_label"].map(lab),
                 cnn_pred=c["prediction"].map(lab), cnn_confidence=c["confidence"],
                 cnn_flag_towards_dominant=c.get("towards_dominant", False))
    s["source_id"] = s["source_id"].astype(str)
    m = s.merge(c[["source_id", "cnn_gold", "cnn_pred", "cnn_confidence", "cnn_flag_towards_dominant"]],
                on="source_id", how="inner")
    n_before = len(m.drop_duplicates("source_id"))
    m = m[m["cnn_gold"] == m["gdef"]].copy()                                  # same gold label
    print(f"matched to CNN predictions: {n_before} minor targets, {len(m.drop_duplicates('source_id'))} with identical gold label")
    m["cnn_correct"] = m["cnn_pred"] == m["gdef"]
    m["cnn_towards_major"] = m["cnn_pred"] == m["major_def"]
    words = m.drop_duplicates("source_id")
    print(f"measurable minor targets ({args.stress}) with a CNN prediction: {len(words)}")
    print(f"  CNN on these words: correct {words['cnn_correct'].mean():.1%}, "
          f"predicted the context MAJOR value {words['cnn_towards_major'].mean():.1%}, "
          f"other error {(~words['cnn_correct'] & ~words['cnn_towards_major']).mean():.1%}")

    rows = []
    for (rec, tts), g in m.groupby(["recognizer", "tts_model"]):
        a = int((g["cnn_towards_major"] & g["tts_pulled"]).sum())
        b = int((g["cnn_towards_major"] & ~g["tts_pulled"]).sum())
        c_ = int((g["cnn_correct"] & g["tts_pulled"]).sum())
        d = int((g["cnn_correct"] & ~g["tts_pulled"]).sum())
        orr, p = fisher_exact([[a, b], [c_, d]], alternative="greater") if min(a + b, c_ + d) else (float("nan"),) * 2
        rows.append(dict(recognizer=rec, tts_model=tts,
                         **{"TTS pull | CNN->major %": 100 * a / (a + b) if a + b else float("nan"),
                            "TTS pull | CNN correct %": 100 * c_ / (c_ + d) if c_ + d else float("nan"),
                            "n CNN->major": a + b, "n CNN correct": c_ + d, "odds_ratio": orr, "fisher_p": p}))
    res = pd.DataFrame(rows)
    print("\n=== Is the TTS pulled to the major value more often on words where the CNN also was? (one-sided Fisher)")
    print(res.round({"TTS pull | CNN->major %": 1, "TTS pull | CNN correct %": 1, "odds_ratio": 2}).to_string(index=False))
    keep = ["recognizer", "tts_model", "word", "source_id", "ctx", "gdef", "major_def", "target_hyp", "tts_pulled",
            "cnn_pred", "cnn_correct", "cnn_towards_major", "cnn_flag_towards_dominant", "cnn_confidence"]
    m[keep].to_csv(args.out, index=False)
    print(f"\nwrote {args.out} (one row per recogniser x TTS model x minor word)")


if __name__ == "__main__":
    main()
