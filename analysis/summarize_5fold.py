"""Summarize the 5-fold LLM results and compare them with the CNN baseline on the same targets.

Everything is scored on the 9-class label set of the prompts ([i] [ɪ] [e] [ḭː] [iː]
[palatal_marker] [j] [æ] other); the CNN predictions are mapped to the same 9 classes, so the
two are directly comparable. All systems are scored against the gold labels of the CNN file
(= final_labeled_dataset.csv); the LLM files are re-scored against them, which needs no new model
run because the predictions do not depend on the label of the target. The context major value is
recomputed from these labels on the training folds (9-class labels, >= 5 word types, unique most
frequent label); major and minor error rates use only targets whose context has a major value.

    python analysis/summarize_5fold.py --llm-dir results/llms_prompting/5fold_aligned \
        --cnn results/supervised/03_all_predictions_with_consistency.csv \
        --out-dir results/llms_prompting/analysis

Writes to --out-dir:
  unified_5fold_summary.csv     mean ± sd over folds: accuracy, macro/weighted F1, major and
                                minor error rate, M2M (share of minor errors that are the major value)
  mcnemar.csv                   paired McNemar tests (continuity-corrected) between systems
  prediction_distribution.csv   how often each label is predicted, per model and condition
  cases_cnn_wrong_llm_right.csv, cases_cnn_right_llm_wrong.csv   targets where only one system is right
  relabelled_targets.csv        targets whose label in the LLM files differs from the reference
"""
import argparse
import os
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score

MODELS = [
    ("ministral3_8b_base", "8B-Base"),
    ("munin_ministral3_8b", "Munin-8B"),
    ("ministral3_8b_inst", "8B-Inst"),
    ("ministral3_14b_base", "14B-Base"),
    ("ministral3_14b_inst", "14B-Inst"),
]
CONDS = ["context_kshot", "context_kshot_rules", "balanced_kshot", "desc_only"]
KEY = ["row_id"]                                  # one row of final_labeled_dataset.csv
CORE8 = {"[i]", "[ɪ]", "[e]", "[ḭː]", "[iː]", "[palatal_marker]", "[j]", "[æ]"}
VOWELS = set("aeiouyæøåAEIOUYÆØÅ")
MIN_ROWS = 7895                                    # smallest fold has 7,895 targets


def nfc(s):
    return s.map(lambda x: x if pd.isna(x) else unicodedata.normalize("NFC", str(x)))


def to9(s):
    """Map labels to the 9 prompt classes; missing values stay missing."""
    return nfc(s).map(lambda x: x if pd.isna(x) or x in CORE8 else "other")


def context_of(left, word, idx):
    """Spelling context as in the prompts: class of the letter before <i> + '@' + up to 3 letters after."""
    left = "#" if pd.isna(left) else str(left)
    cls = "#" if left == "#" else "V" if left in VOWELS else "C" if left.isalpha() else "S"
    return f"{cls}@{word[int(idx) + 1:int(idx) + 4]}"


def context_major(train, contexts, min_types=5):
    """Unique most frequent 9-class label of each context among the training word types."""
    types = train.drop_duplicates(["word", "i_index", "gold9"])
    counts = types.groupby(["context", "gold9"]).size().unstack(fill_value=0)
    major = {}
    for ctx, row in counts.iterrows():
        if row.sum() >= min_types:
            top = row.nlargest(2)
            if len(top) == 1 or top.iloc[0] > top.iloc[1]:
                major[ctx] = top.index[0]
    return contexts.map(major)


def eval_fold(df):
    g, p = df["gold9"], df["pred9"]
    elig = df[df["major9"].notna()]                 # only targets whose context has a clear major value
    maj, mnr = elig[~elig["is_minor"].astype(bool)], elig[elig["is_minor"].astype(bool)]
    mw = mnr[mnr["gold9"] != mnr["pred9"]]
    return [
        accuracy_score(g, p),
        f1_score(g, p, average="macro", zero_division=0),
        f1_score(g, p, average="weighted", zero_division=0),
        (maj["gold9"] != maj["pred9"]).mean() if len(maj) else np.nan,
        (mnr["gold9"] != mnr["pred9"]).mean() if len(mnr) else np.nan,
        (mw["pred9"] == mw["major9"]).mean() if len(mw) else np.nan,
    ]


def summary_row(name, cond, folds):
    arr = np.array([eval_fold(d) for d in folds])
    m, s = arr.mean(0), arr.std(0, ddof=1)
    cols = ["Acc", "MacroF1", "WgtF1", "MajErr", "MinErr", "M2M"]
    row = {"Model": name, "Cond": cond}
    for k, c in enumerate(cols):
        row[c] = f"{m[k]:.3f}±{s[k]:.3f}"
    return row


def mcnemar(df1, df2, n1, n2):
    m = df1[KEY + ["gold9", "pred9"]].merge(df2[KEY + ["pred9"]], on=KEY, suffixes=("_a", "_b"))
    a, b = m["pred9_a"] == m["gold9"], m["pred9_b"] == m["gold9"]
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    st = ((abs(n10 - n01) - 1) ** 2) / (n10 + n01) if (n10 + n01) else 0.0
    return dict(A=n1, B=n2, n=len(m), acc_A=a.mean(), acc_B=b.mean(), diff=a.mean() - b.mean(),
                A_right_B_wrong=n10, A_wrong_B_right=n01, chi2=st, p=chi2.sf(st, 1), oracle=(a | b).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm-dir", required=True, help="folder with <model>_bf16_fold<k>_<condition>.csv")
    ap.add_argument("--cnn", required=True, help="03_all_predictions_with_consistency.csv")
    ap.add_argument("--cnn-model", default="CNN whole word + stress relation",
                    help="value of the 'model' column to use from the CNN file")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pd.set_option("display.width", 220)

    # 1. reference labels: the gold labels of the CNN file (= final_labeled_dataset.csv), used for
    #    every system, and the context major value recomputed from them on the training folds
    base = pd.read_csv(args.cnn, low_memory=False)
    base = base[base["model"] == args.cnn_model].rename(columns={"dataset_row_index": "row_id"})
    G = base[["row_id", "fold", "word", "i_index", "left_letter", "gold_label"]].copy()
    assert G["row_id"].is_unique
    G["gold9"] = to9(G["gold_label"])
    G["context"] = [context_of(l, w, i) for l, w, i in zip(G["left_letter"], G["word"].astype(str), G["i_index"])]
    G["major9"] = np.nan
    G["major9"] = G["major9"].astype(object)
    for f in range(1, 6):
        G.loc[G["fold"] == f, "major9"] = context_major(G[G["fold"] != f], G.loc[G["fold"] == f, "context"])
    G["is_minor"] = G["major9"].notna() & (G["gold9"] != G["major9"])
    ref = G[["row_id", "word", "i_index", "gold9", "major9", "is_minor"]]

    # 2. LLM results (only model x condition combinations with all 5 folds complete), re-scored
    #    against the reference labels; the predictions themselves do not depend on the target's label
    llm, rows, dist, checked = {}, [], [], False
    for mk, mn in MODELS:
        for c in CONDS:
            paths = [os.path.join(args.llm_dir, f"{mk}_bf16_fold{f}_{c}.csv") for f in range(1, 6)]
            if not all(os.path.exists(p) for p in paths):
                print(f"skip {mk} {c}: not all 5 folds present")
                continue
            folds = []
            for p in paths:
                d = pd.read_csv(p).merge(ref, on="row_id", how="left", suffixes=("_file", ""))
                d["pred9"] = to9(d["pred_label"])
                folds.append(d)
            if any(len(d) < MIN_ROWS for d in folds):
                print(f"skip {mk} {c}: a fold is incomplete")
                continue
            allf = pd.concat(folds, ignore_index=True)
            if not checked:                      # same targets in every file, so check once
                bad_pos = (allf["word_file"].astype(str) != allf["word"].astype(str)) | (allf["i_index_file"] != allf["i_index"])
                file_gold, file_major = to9(allf["gold_label"]), to9(allf["context_major"])
                n_gold = int((~bad_pos & (file_gold != allf["gold9"])).sum())
                n_major = int((~bad_pos & (file_major.fillna("-") != allf["major9"].fillna("-"))).sum())
                print(f"alignment check: {int(bad_pos.sum())} rows point to a different word or <i> (must be 0)")
                print(f"re-scoring: {n_gold} targets have a different gold label in the LLM files than in the "
                      f"reference lexicon, {n_major} a different context major value; the reference is used")
                if bad_pos.any():
                    raise SystemExit("LLM rows and CNN rows do not refer to the same targets")
                if n_gold:
                    cols = ["row_id", "word", "i_index", "gold_label", "gold9"]
                    allf.loc[file_gold != allf["gold9"], cols].rename(
                        columns={"gold_label": "llm_file_gold", "gold9": "reference_gold9"}).to_csv(
                        os.path.join(args.out_dir, "relabelled_targets.csv"), index=False)
                checked = True
            rows.append(summary_row(mn, c, folds))
            llm[(mk, c)] = allf
            vc = allf["pred9"].value_counts(normalize=True)
            dist.append({"Model": mn, "Cond": c, **vc.round(3).to_dict()})
    if not llm:
        raise SystemExit(f"no complete LLM results in {args.llm_dir}")

    # 3. CNN baseline on the same targets, mapped to the same 9 classes
    cnn = base[["row_id", "fold", "prediction", "confidence", "target_i_stressed"]].merge(ref, on="row_id")
    cnn["pred9"] = to9(cnn["prediction"])
    ref_key = next(iter(llm))
    rows.append(summary_row("CNN+stress", "supervised (9-class)", [cnn[cnn["fold"] == f] for f in range(1, 6)]))
    gold = pd.DataFrame({"Model": ["gold"], "Cond": ["-"], **{k: [v] for k, v in
                         llm[ref_key]["gold9"].value_counts(normalize=True).round(3).items()}})
    dist = pd.concat([gold, pd.DataFrame(dist)], ignore_index=True).fillna(0)

    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(args.out_dir, "unified_5fold_summary.csv"), index=False)
    dist.to_csv(os.path.join(args.out_dir, "prediction_distribution.csv"), index=False)
    print("=== 5-fold summary (9-class labels, mean ± sd over folds)")
    print(sdf.to_string(index=False))
    print("\n=== share of each predicted label (first row: gold distribution)")
    print(dist.to_string(index=False))

    # 3. paired McNemar tests
    pairs = [((("cnn",), "CNN+stress"), (("ministral3_8b_base", "context_kshot"), "8B-Base(kshot)")),
             ((("cnn",), "CNN+stress"), (("ministral3_14b_base", "context_kshot"), "14B-Base(kshot)"))]
    for mk, mn in MODELS:
        pairs.append((((mk, "context_kshot"), f"{mn}(kshot)"), ((mk, "context_kshot_rules"), f"{mn}(+rules)")))
        pairs.append((((mk, "context_kshot"), f"{mn}(kshot)"), ((mk, "balanced_kshot"), f"{mn}(balanced)")))
    pairs += [((("ministral3_8b_base", "context_kshot"), "8B-Base(kshot)"), (("munin_ministral3_8b", "context_kshot"), "Munin-8B(kshot)")),
              ((("ministral3_8b_base", "context_kshot"), "8B-Base(kshot)"), (("ministral3_8b_inst", "context_kshot"), "8B-Inst(kshot)")),
              ((("ministral3_14b_base", "context_kshot"), "14B-Base(kshot)"), (("ministral3_14b_inst", "context_kshot"), "14B-Inst(kshot)"))]
    get = lambda k: cnn if k == ("cnn",) else llm.get(k)
    mc = [mcnemar(get(ka), get(kb), na, nb) for (ka, na), (kb, nb) in pairs
          if get(ka) is not None and get(kb) is not None]
    mcd = pd.DataFrame(mc)
    mcd.to_csv(os.path.join(args.out_dir, "mcnemar.csv"), index=False)
    print("\n=== paired McNemar tests (oracle = share right in at least one of the two)")
    print(mcd.round({"acc_A": 4, "acc_B": 4, "diff": 4, "chi2": 2, "oracle": 4}).to_string(index=False))

    # 4. targets where only the CNN or only the best LLM (8B-Base, context_kshot) is right
    if ("ministral3_8b_base", "context_kshot") in llm:
        b = llm[("ministral3_8b_base", "context_kshot")]
        m = cnn[KEY + ["fold", "word", "i_index", "gold9", "pred9", "confidence", "target_i_stressed"]].merge(
            b[KEY + ["marked_word", "context", "major9", "is_minor", "pred9", "confidence"]],
            on=KEY, suffixes=("_cnn", "_llm"))
        cnn_ok, llm_ok = m["pred9_cnn"] == m["gold9"], m["pred9_llm"] == m["gold9"]
        m[~cnn_ok & llm_ok].sort_values("confidence_llm", ascending=False).to_csv(
            os.path.join(args.out_dir, "cases_cnn_wrong_llm_right.csv"), index=False)
        m[cnn_ok & ~llm_ok].sort_values("confidence_cnn", ascending=False).to_csv(
            os.path.join(args.out_dir, "cases_cnn_right_llm_wrong.csv"), index=False)
        print(f"\nCNN wrong, LLM right: {int((~cnn_ok & llm_ok).sum())} | CNN right, LLM wrong: "
              f"{int((cnn_ok & ~llm_ok).sum())} | both wrong: {int((~cnn_ok & ~llm_ok).sum())}")
    print(f"\nwrote tables to {args.out_dir}")


if __name__ == "__main__":
    main()
