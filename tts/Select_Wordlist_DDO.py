"""
Stratified sampling of 1,000 words to request DDO pronunciation audio for.

Unit = one word (lemma). A word with several i's is aggregated:
  - minority  : at least one i in the word has a gold label that is NOT the
                dominant label of its context (column gold_is_dominant == False)
  - cnn_error : the CNN got at least one i in the word wrong

Strata (default quotas, total 1000):
  MIN_ERR  minority word, CNN wrong     250
  MIN_COR  minority word, CNN right     250
  MAJ_ERR  majority word, CNN wrong     100
  MAJ_COR  majority word, CNN right     400  <- matched to the contexts
                                               (leftclass_right3) of the sampled
                                               minority words, so minority vs
                                               majority is compared within the
                                               same spelling context
Before filling the quotas, every gold label gets at least MIN_PER_LABEL words
(or all available), so rare realizations are covered.

Excluded: COR.OPEN entries and proper nouns (not in DDO), multi-word entries,
abbreviations, prefixes, words whose context was unseen in training
(minority/majority undefined). Homographs are deduplicated by spelling,
since one spelling = one recording request.

Usage:
  python sample_ddo_words.py 03_all_predictions_with_consistency.csv --outdir ddo_sample
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

QUOTAS = {"MIN_ERR": 250, "MIN_COR": 250, "MAJ_ERR": 100, "MAJ_COR": 400}
MIN_PER_LABEL = 8
EXCLUDE_POS = {"prop", "flerord", "iflerord", "fork", "præfiks"}
STRATUM_PRIORITY = ["MIN_ERR", "MIN_COR", "MAJ_ERR", "MAJ_COR"]


def to_bool(s):
    return s.map({True: True, False: False, "True": True, "False": False})


def build_word_table(df):
    df = df.copy()
    df["correct"] = to_bool(df["correct"])
    df["gold_is_dominant"] = to_bool(df["gold_is_dominant"])
    df["high_confidence_error"] = to_bool(df["high_confidence_error"]).fillna(False)

    df = df[~df["source_id"].str.startswith("COR.OPEN")]
    df = df[~df["pos"].isin(EXCLUDE_POS)]
    df = df[~df["word"].str.contains(" ", regex=False)]

    rows = []
    for sid, g in df.groupby("source_id", sort=False):
        if g["gold_is_dominant"].isna().all():
            continue  # context unseen -> majority/minority undefined
        minority = (g["gold_is_dominant"] == False).any()
        cnn_error = (~g["correct"]).any()
        # key row: the i that makes the word interesting (minority > error > first)
        key = g[g["gold_is_dominant"] == False]
        if key.empty:
            key = g[~g["correct"]]
        if key.empty:
            key = g
        k = key.iloc[0]
        stratum = ("MIN" if minority else "MAJ") + ("_ERR" if cnn_error else "_COR")
        rows.append({
            "source_id": sid,
            "word": g["word"].iloc[0],
            "word_lower": g["word"].iloc[0].lower(),
            "pos": g["pos"].iloc[0],
            "ipa": g["ipa"].iloc[0],
            "n_i": len(g),
            "gold_labels": "|".join(g.sort_values("i_occurrence")["gold_label"]),
            "predictions": "|".join(g.sort_values("i_occurrence")["prediction"]),
            "key_i_occurrence": k["i_occurrence"],
            "key_gold": k["gold_label"],
            "key_prediction": k["prediction"],
            "key_dominant_labels": k["dominant_labels"],
            "context": k["leftclass_right3"],
            "minority": minority,
            "cnn_error": cnn_error,
            "high_confidence_error": bool(g["high_confidence_error"].any()),
            "stratum": stratum,
        })
    w = pd.DataFrame(rows)

    # one spelling = one recording: keep the most "interesting" homograph
    w["prio"] = w["stratum"].map({s: i for i, s in enumerate(STRATUM_PRIORITY)})
    w = w.sort_values(["word_lower", "prio"]).drop_duplicates("word_lower")
    return w.drop(columns="prio").reset_index(drop=True)


def sample(w, rng):
    chosen = set()
    reason = {}

    def take(idx, why):
        for i in idx:
            if i not in chosen:
                chosen.add(i)
                reason[i] = why

    # 1) label coverage
    lab = w.assign(lbl=w["gold_labels"].str.split("|")).explode("lbl")
    for lbl, g in lab.groupby("lbl"):
        idx = rng.permutation(g.index.unique().to_numpy())
        take(idx[:MIN_PER_LABEL], f"coverage:{lbl}")

    def n_in(stratum):
        return sum(w.loc[i, "stratum"] == stratum for i in chosen)

    # 2) minority strata + majority errors: random fill up to quota
    for s in ["MIN_ERR", "MIN_COR", "MAJ_ERR"]:
        pool = rng.permutation(w.index[(w["stratum"] == s) & ~w.index.isin(chosen)].to_numpy())
        take(pool[: max(0, QUOTAS[s] - n_in(s))], "quota")

    # 3) majority-correct matched to contexts of the chosen minority words
    need = QUOTAS["MAJ_COR"] - n_in("MAJ_COR")
    maj = w[(w["stratum"] == "MAJ_COR") & ~w.index.isin(chosen)]
    by_ctx = {c: list(rng.permutation(g.index)) for c, g in maj.groupby("context")}
    min_ctx = [w.loc[i, "context"] for i in sorted(chosen) if w.loc[i, "minority"]]
    min_ctx = list(rng.permutation(np.array(min_ctx, dtype=object)))
    for c in min_ctx:
        if need <= 0:
            break
        if by_ctx.get(c):
            take([by_ctx[c].pop()], f"matched:{c}")
            need -= 1
    if need > 0:  # fallback: random majority-correct words
        pool = rng.permutation(w.index[(w["stratum"] == "MAJ_COR") & ~w.index.isin(chosen)].to_numpy())
        take(pool[:need], "quota_unmatched")

    out = w.loc[sorted(chosen)].copy()
    out["selection_reason"] = [reason[i] for i in out.index]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions_csv")
    ap.add_argument("--outdir", default="ddo_sample")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    df = pd.read_csv(a.predictions_csv, low_memory=False, encoding="utf-8-sig")
    w = build_word_table(df)
    s = sample(w, rng).sort_values(["stratum", "word_lower"])

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "DDO_sample_1000_full.csv", index=False)
    s[["source_id", "word", "pos"]].to_csv(out / "DDO_wordlist_for_DSL.csv", index=False)

    print(f"Eligible words: {len(w)}")
    print(w["stratum"].value_counts().rename("available").to_frame()
          .join(s["stratum"].value_counts().rename("sampled")))
    print(f"\nSampled total: {len(s)}")
    print(f"High-confidence CNN errors in sample: {s['high_confidence_error'].sum()}")
    print(f"MAJ_COR matched to a minority context: "
          f"{s['selection_reason'].str.startswith('matched').sum()}")
    lab = s["gold_labels"].str.split("|").explode().value_counts()
    print("\nGold labels (per i) in sample:\n" + lab.to_string())


if __name__ == "__main__":
    main()