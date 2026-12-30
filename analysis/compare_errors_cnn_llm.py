"""Do the LLMs make the same errors as the CNN?

Same targets, folds, 9-class labels and reference lexicon as summarize_5fold.py (which must be in
the same folder). For each LLM (model x condition) compared with the CNN:

  1. overlap      Are the LLM's errors concentrated on the targets the CNN gets wrong?
                  P(LLM wrong | CNN wrong) vs P(LLM wrong | CNN right), odds ratio, Fisher test;
                  Jaccard overlap of the two error sets.
  2. same label   When both are wrong, do they choose the same wrong label? Observed share vs the
                  share expected if the LLM picked its wrong labels independently of the CNN
                  (from the LLM's own distribution of wrong labels for each gold label).
  3. pull         Minor targets: is the LLM pulled to the major value more often where the CNN is too?
  4. contexts     Spearman correlation of error rates across spelling contexts (>= --min-ctx targets).
  5. transitions  Spearman correlation of gold -> predicted error counts; shared top transitions.
  6. consistency  Error rate by consistency of the gold label in its context (training folds):
                  does the error rate of both rise in the same way as consistency falls?

    python analysis/compare_errors_cnn_llm.py --llm-dir results/llms_prompting/5fold_aligned \
        --cnn results/supervised/03_all_predictions_with_consistency.csv \
        --out-dir results/llms_prompting/error_patterns
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_5fold import CONDS, MIN_ROWS, MODELS, context_major, context_of, to9  # noqa: E402

BINS = [0, .2, .4, .6, .8, 1.0001]
BIN_LABELS = ["0-.20", ".20-.40", ".40-.60", ".60-.80", ".80-1.00"]


def reference(cnn_path, cnn_model):
    base = pd.read_csv(cnn_path, low_memory=False)
    base = base[base["model"] == cnn_model].rename(columns={"dataset_row_index": "row_id"})
    G = base[["row_id", "fold", "word", "i_index", "left_letter", "gold_label", "prediction"]].copy()
    G["gold9"], G["cnn9"] = to9(G["gold_label"]), to9(G["prediction"])
    G["context"] = [context_of(l, w, i) for l, w, i in zip(G["left_letter"], G["word"].astype(str), G["i_index"])]
    G["major9"], G["consistency"] = pd.Series(np.nan, index=G.index, dtype=object), np.nan
    for f in range(1, 6):
        tr, te = G[G["fold"] != f], G["fold"] == f
        G.loc[te, "major9"] = context_major(tr, G.loc[te, "context"])
        types = tr.drop_duplicates(["word", "i_index", "gold9"])
        share = types.groupby("context")["gold9"].value_counts(normalize=True)
        G.loc[te, "consistency"] = [share.get((c, g), 0.0) if c in share.index.get_level_values(0) else np.nan
                                    for c, g in zip(G.loc[te, "context"], G.loc[te, "gold9"])]
    G["is_minor"] = G["major9"].notna() & (G["gold9"] != G["major9"])
    return G


def load_llm(llm_dir, mk, c):
    paths = [os.path.join(llm_dir, f"{mk}_bf16_fold{f}_{c}.csv") for f in range(1, 6)]
    if not all(os.path.exists(p) for p in paths):
        return None
    d = [pd.read_csv(p, usecols=["row_id", "pred_label"]) for p in paths]
    if any(len(x) < MIN_ROWS for x in d):
        return None
    d = pd.concat(d, ignore_index=True)
    return d.assign(llm9=to9(d["pred_label"]))[["row_id", "llm9"]]


def compare(G, L, name, cond, min_ctx):
    m = G.merge(L, on="row_id")
    ce, le = m["cnn9"] != m["gold9"], m["llm9"] != m["gold9"]
    a, b, c_, d = int((ce & le).sum()), int((ce & ~le).sum()), int((~ce & le).sum()), int((~ce & ~le).sum())
    orr, p = fisher_exact([[a, b], [c_, d]], alternative="greater")
    both = m[ce & le]
    # expected agreement on the wrong label if the LLM chose among its own wrong labels at random
    wrong = m[le]
    dist = wrong.groupby("gold9")["llm9"].value_counts(normalize=True)
    exp_same = np.mean([dist.get((g, x), 0.0) for g, x in zip(both["gold9"], both["cnn9"])]) if len(both) else np.nan
    mn = m[m["is_minor"]]
    cnn_pull, llm_pull = mn["cnn9"] == mn["major9"], mn["llm9"] == mn["major9"]
    cnn_ok = mn["cnn9"] == mn["gold9"]
    ov = dict(Model=name, Cond=cond, n=len(m), cnn_errors=a + b, llm_errors=a + c_, both_wrong=a,
              jaccard=a / (a + b + c_),
              p_llm_wrong_if_cnn_wrong=a / (a + b), p_llm_wrong_if_cnn_right=c_ / (c_ + d),
              odds_ratio=orr, fisher_p=p,
              same_wrong_label=(both["cnn9"] == both["llm9"]).mean() if len(both) else np.nan,
              same_wrong_label_expected=exp_same,
              minor_n=len(mn), p_llm_pulled_if_cnn_pulled=llm_pull[cnn_pull].mean(),
              p_llm_pulled_if_cnn_right=llm_pull[cnn_ok].mean())

    # contexts
    g = m.assign(ce=ce, le=le).groupby("context").agg(n=("ce", "size"), cnn_err=("ce", "mean"), llm_err=("le", "mean"))
    g = g[g["n"] >= min_ctx]
    rho_ctx = spearmanr(g["cnn_err"], g["llm_err"]).statistic if len(g) > 2 else np.nan
    ctx = g.assign(Model=name, Cond=cond).reset_index()

    # transitions (errors only)
    tc = m[ce].groupby(["gold9", "cnn9"]).size().rename("cnn")
    tl = m[le].groupby(["gold9", "llm9"]).size().rename("llm")
    tc.index.names = tl.index.names = ["gold", "pred"]
    tr = pd.concat([tc, tl], axis=1).fillna(0)
    rho_tr = spearmanr(tr["cnn"], tr["llm"]).statistic if len(tr) > 2 else np.nan
    top_c = set(tr["cnn"].nlargest(10).index)
    top_l = set(tr["llm"].nlargest(10).index)
    tr = tr.assign(Model=name, Cond=cond).reset_index()

    # consistency bins
    cb = m.assign(ce=ce, le=le, bin=pd.cut(m["consistency"], BINS, labels=BIN_LABELS, right=False))
    cbin = cb.groupby("bin", observed=False).agg(n=("ce", "size"), cnn_err=("ce", "mean"), llm_err=("le", "mean"))
    cbin = cbin.assign(Model=name, Cond=cond).reset_index()

    ov.update(contexts=len(g), spearman_contexts=rho_ctx, transitions=len(tr),
              spearman_transitions=rho_tr, shared_top10_transitions=len(top_c & top_l))
    return ov, ctx, tr, cbin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm-dir", required=True)
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--cnn-model", default="CNN whole word + stress relation")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", nargs="+", default=CONDS, choices=CONDS)
    ap.add_argument("--min-ctx", type=int, default=20, help="minimum targets per context for the correlation")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    pd.set_option("display.width", 240)

    G = reference(args.cnn, args.cnn_model)
    res, ctxs, trs, bins = [], [], [], []
    for mk, mn in MODELS:
        for c in args.conditions:
            L = load_llm(args.llm_dir, mk, c)
            if L is None:
                print(f"skip {mk} {c}: not all 5 folds complete")
                continue
            ov, ctx, tr, cb = compare(G, L, mn, c, args.min_ctx)
            res.append(ov); ctxs.append(ctx); trs.append(tr); bins.append(cb)
    if not res:
        raise SystemExit(f"no complete LLM results in {args.llm_dir}")
    R = pd.DataFrame(res)
    R.to_csv(os.path.join(args.out_dir, "error_overlap.csv"), index=False)
    pd.concat(ctxs).to_csv(os.path.join(args.out_dir, "context_error_rates.csv"), index=False)
    pd.concat(trs).to_csv(os.path.join(args.out_dir, "transitions_cnn_vs_llm.csv"), index=False)
    B = pd.concat(bins)
    B.to_csv(os.path.join(args.out_dir, "consistency_bins.csv"), index=False)

    print("=== 1-3. error overlap with the CNN")
    cols = ["Model", "Cond", "cnn_errors", "llm_errors", "both_wrong", "jaccard", "p_llm_wrong_if_cnn_wrong",
            "p_llm_wrong_if_cnn_right", "odds_ratio", "same_wrong_label", "same_wrong_label_expected",
            "p_llm_pulled_if_cnn_pulled", "p_llm_pulled_if_cnn_right"]
    print(R[cols].round(3).to_string(index=False))
    print("\n=== 4-5. same contexts and same transitions? (Spearman correlation with the CNN)")
    print(R[["Model", "Cond", "contexts", "spearman_contexts", "transitions", "spearman_transitions",
             "shared_top10_transitions"]].round(3).to_string(index=False))
    print("\n=== 6. error rate by consistency of the gold label in its context (CNN vs LLM)")
    piv = B.pivot_table(index=["Model", "Cond"], columns="bin", values="llm_err", observed=False)[BIN_LABELS]
    cnn_row = B.drop_duplicates("bin").set_index("bin")["cnn_err"].reindex(BIN_LABELS)
    piv.loc[("CNN+stress", "supervised"), :] = cnn_row.values
    print(piv.round(3).to_string())
    print(f"\nwrote tables to {args.out_dir}")


if __name__ == "__main__":
    main()
