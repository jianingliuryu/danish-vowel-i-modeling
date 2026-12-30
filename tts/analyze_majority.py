"""Major / minor pronunciation analysis of the target <i> in TTS output, using the definition
of the CNN study (CNN_Consistency.ipynb / Distribution.ipynb), with the NST human-speech
control as baseline.

Definition (frozen from the reference lexicon, final_labeled_dataset.csv):
  context c      = leftclass_right3: class of the letter before <i> (C/V/#) + '@' + up to 3 letters after
  P(p | c)       = type-based: each word + i_index + pronunciation counted once
  major value    = unique most frequent p in c, if c has >= --min-types lexical types and
                   P(major | c) > --min-share; otherwise the context is not used
  minor word     = gold pronunciation != major value of its context
Measures (per recogniser and TTS model, NST human speech as baseline):
  minor->major %          = minor targets heard as the context's major value
  towards-major % (errors) = among minor targets heard differently from the dictionary,
                             the share heard as the major value (CNN 'towards_dominant')

Two label levels:
  definition   the exact CNN labels (default --def-level full): [ɪ] vs [i], length and stød are kept,
               because in the lexicon they carry lexical information (e.g. loanwords).
  measurement  what can be read off the audio: vowel quality, with length, stød and the [ɪ]/[i]
               difference removed (the recognisers cannot hear them reliably).
A minor word whose minor value differs from the major value ONLY in [ɪ]/[i], length or stød is
'not measurable from audio' and is excluded from the minor->major measures (and counted).

Run from /work/ATDL_2/PP:
    python danpass_phone_recognizer/analyze_majority.py
"""
from __future__ import annotations

import argparse
import unicodedata

import pandas as pd

pd.set_option("display.width", 230)
pd.set_option("display.max_rows", 300)
VOWELS = set("aeiouyæøåAEIOUYÆØÅ")
SPECIAL = {"palatal_marker", "silent"}


def char_class(ch: str) -> str:
    if ch == "":
        return "#"
    if ch in VOWELS:
        return "V"
    if ch.isalpha():
        return "C"
    return ch.casefold()


def leftclass_right3(word: str, i_index: int) -> str:
    left = word[i_index - 1] if i_index > 0 else ""
    return char_class(left) + "@" + word[i_index + 1: i_index + 4].casefold()


def make_label_fn(level: str, merge_ih: bool):
    def full(label) -> str:
        s = unicodedata.normalize("NFC", str(label)).strip().strip("[]").strip()
        return s

    def quality(label) -> str:
        s = full(label)
        if s in SPECIAL or s == "":
            return s
        s = unicodedata.normalize("NFD", s)
        s = "".join(c for c in s if not unicodedata.combining(c) and c not in "ːˑˀʔ")
        s = s[:1]
        if merge_ih and s == "ɪ":
            s = "i"
        return s
    return full if level == "full" else quality


def nth_i_index(word: str, occ: int) -> int | None:
    pos = [k for k, ch in enumerate(word) if ch.casefold() == "i"]
    return pos[occ - 1] if 1 <= occ <= len(pos) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexicon", default="data/lexicon/final_labeled_dataset.csv")
    ap.add_argument("--targets", default="full_set/full_targets.csv")
    ap.add_argument("--tts", default="pr_full/benchmark_compare3/file_scores.csv")
    ap.add_argument("--nst", default="pr_nst/benchmark/file_scores.csv")
    ap.add_argument("--def-level", choices=["full", "quality"], default="full",
                    help="labels used to DEFINE major/minor (full = exact CNN labels)")
    ap.add_argument("--min-types", type=int, default=5)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--stress", choices=["stressed", "all"], default="stressed",
                    help="which TTS/NST targets to analyse (the lexicon distribution always uses all)")
    ap.add_argument("--min-phones-nst", type=int, default=5)
    ap.add_argument("--out-prefix", default="pr_full/majority")
    args = ap.parse_args()
    lab = make_label_fn(args.def_level, merge_ih=False)        # definition labels
    meas = make_label_fn("quality", merge_ih=True)              # what audio can resolve

    # ---------- 1. reference distribution P(p | c) from the lexicon (type-based)
    lex = pd.read_csv(args.lexicon, low_memory=False).dropna(subset=["word", "i_index", "gold_label"])
    lex["i_index"] = pd.to_numeric(lex["i_index"], errors="coerce")
    lex = lex.dropna(subset=["i_index"]).copy()
    lex["i_index"] = lex["i_index"].astype(int)
    lex["word"] = lex["word"].astype(str)
    lex["ctx"] = [leftclass_right3(w, i) for w, i in zip(lex["word"], lex["i_index"])]
    lex["lab"] = lex["gold_label"].map(lab)
    lex["wkey"] = lex["word"].str.casefold()
    types = lex.drop_duplicates(["wkey", "i_index", "lab"])
    dist = types.groupby(["ctx", "lab"]).size().rename("n").reset_index()
    dist["ctx_types"] = dist.groupby("ctx")["n"].transform("sum")
    dist["share"] = dist["n"] / dist["ctx_types"]
    dist = dist.sort_values(["ctx", "n"], ascending=[True, False])
    top = dist.groupby("ctx").head(2).copy()
    top["rank"] = top.groupby("ctx").cumcount()
    first = top[top["rank"] == 0].set_index("ctx")
    second_n = top[top["rank"] == 1].set_index("ctx")["n"]
    first["unique"] = first["n"] > second_n.reindex(first.index).fillna(-1)
    ok = first[(first["ctx_types"] >= args.min_types) & first["unique"] & (first["share"] > args.min_share)]
    major = ok["lab"]
    dist.to_csv(f"{args.out_prefix}_lexicon_distribution.csv", index=False)
    print(f"lexicon: {len(lex)} rows, {len(types)} lexical types, {lex['ctx'].nunique()} contexts; "
          f"{len(major)} contexts have a clear major value (>= {args.min_types} types, unique, share > {args.min_share})")
    print(f"definition labels: {args.def_level} | measurement: vowel quality, [ɪ]=[i], no length/stød")

    # ---------- 2. map TTS / NST targets to their context
    t = pd.read_csv(args.targets, low_memory=False)
    src_idx = dict(zip(lex["source_id"].astype(str), lex["i_index"])) if "source_id" in lex else {}
    def target_index(r):
        if str(r.get("source_id", "")) in src_idx:
            return src_idx[str(r["source_id"])]
        return nth_i_index(str(r["word"]), int(r.get("occ", 1) or 1))
    t["i_index"] = t.apply(target_index, axis=1)
    t = t.dropna(subset=["i_index"])
    t["ctx"] = [leftclass_right3(str(w), int(i)) for w, i in zip(t["word"], t["i_index"])]
    keys = ["item_id", "occ", "variant"]
    for k in ("occ", "variant"):
        t[k] = pd.to_numeric(t[k], errors="coerce").fillna(0).astype(int)
    info = t[keys + ["ctx"]].drop_duplicates(keys)

    def prep(path, source):
        s = pd.read_csv(path, keep_default_na=False, low_memory=False)
        s["target_err"] = pd.to_numeric(s["target_err"], errors="coerce")
        s = s[s["target_err"].notna()].copy()
        if args.stress == "stressed":
            s = s[s["stress"].astype(str) == "stressed"]
        for k in ("occ", "variant"):
            s[k] = pd.to_numeric(s[k], errors="coerce").fillna(0).astype(int)
        s = s.merge(info, on=keys, how="inner")
        s = s[s["ctx"].isin(major.index)].copy()
        s["gdef"] = s["gold_label"].map(lab)
        s["major_def"] = s["ctx"].map(major)
        s["minor"] = s["gdef"] != s["major_def"]
        s["gl"] = s["gold_label"].map(meas)                     # measurement level
        s["hl"] = s["target_hyp"].map(meas)
        s["major"] = s["major_def"].map(meas)
        s["measurable"] = ~s["minor"] | (s["gl"] != s["major"])
        s["source"] = source(s)
        return s

    tts = prep(args.tts, lambda s: s["tts_model"])
    nst = prep(args.nst, lambda s: pd.Series("NST human", index=s.index))
    nst = nst[(nst["condition"] == "nst_sent") & (nst["n_gold"] >= args.min_phones_nst)]
    print(f"targets in clear contexts ({args.stress}): TTS {len(tts)}, NST {len(nst)} "
          f"({nst['item_id'].nunique()} words; {nst['minor'].mean():.1%} minor)")

    def summarise(g):
        mj = g[~g["minor"]]
        mn = g[g["minor"] & g["measurable"]]
        mn_err = mn[mn["hl"] != mn["gl"]]
        pct = lambda x: 100 * x.mean() if len(x) else float("nan")
        return pd.Series({
            "n_major": len(mj), "major: heard dict %": pct(mj["hl"] == mj["gl"]),
            "n_minor_excluded": int((g["minor"] & ~g["measurable"]).sum()),
            "n_minor": len(mn), "minor: heard dict %": pct(mn["hl"] == mn["gl"]),
            "minor->major %": pct(mn["hl"] == mn["major"]),
            "towards-major % of minor errors": pct(mn_err["hl"] == mn_err["major"]),
        })

    allr = pd.concat([tts, nst], ignore_index=True)
    res = allr.groupby(["recognizer", "source"]).apply(summarise).round(1)
    print("\n=== all words in clear contexts (NST: only words found in NST sentences)")
    print(res.to_string())
    words = set(nst["item_id"])
    res_m = allr[allr["item_id"].isin(words)].groupby(["recognizer", "source"]).apply(summarise).round(1)
    print("\n=== matched words only (the same words in TTS and NST)")
    print(res_m.to_string())

    rows = []
    for rec, g in res_m.groupby(level=0):
        if (rec, "NST human") not in g.index:
            continue
        b = g.loc[(rec, "NST human")]
        for (_, src), r in g.iterrows():
            if src != "NST human":
                rows.append({"recognizer": rec, "tts_model": src,
                             "minor->major: NST": b["minor->major %"], "TTS": r["minor->major %"],
                             "excess": r["minor->major %"] - b["minor->major %"],
                             "major: heard dict NST": b["major: heard dict %"],
                             "TTS ": r["major: heard dict %"]})
    ex = pd.DataFrame(rows).round(1)
    print("\n=== minor->major: TTS minus NST human baseline (matched words, same recogniser)")
    print(ex.to_string(index=False))

    excl = (tts[tts["minor"] & ~tts["measurable"]].drop_duplicates(["item_id", "occ"])
            .groupby(["gdef", "major_def"]).size().rename("n_targets").reset_index()
            .sort_values("n_targets", ascending=False))
    print("\n=== minor targets NOT measurable from audio (minor and major differ only in [ɪ]/[i], length or stød)")
    print(excl.head(15).to_string(index=False))
    meas_pairs = (tts[tts["minor"] & tts["measurable"]].drop_duplicates(["item_id", "occ"])
                  .groupby(["gdef", "major_def"]).size().rename("n_targets").reset_index()
                  .sort_values("n_targets", ascending=False))
    print("\n=== measurable minor -> major pairs in the TTS word list (dictionary minor value, context major value)")
    print(meas_pairs.head(15).to_string(index=False))
    # ---------- statistics (word level, paired)
    import numpy as np
    from scipy.stats import binomtest
    mm = allr[allr["minor"] & allr["measurable"]].copy()
    mm["pull"] = (mm["hl"] == mm["major"]).astype(float)
    wl = mm.groupby(["recognizer", "source", "item_id", "occ"])["pull"].mean()
    rng = np.random.default_rng(0)
    st_rows = []
    for rec in sorted(mm["recognizer"].unique()):
        if (rec, "NST human") not in wl.index.droplevel([2, 3]).unique():
            continue
        base_w = wl.loc[(rec, "NST human")]
        for src in sorted(tts["source"].unique()):
            if (rec, src) not in wl.index.droplevel([2, 3]).unique():
                continue
            t_w = wl.loc[(rec, src)]
            common = base_w.index.intersection(t_w.index)
            d = (t_w.loc[common] - base_w.loc[common]).to_numpy()
            if len(d) < 5:
                continue
            boots = rng.choice(d, (2000, len(d))).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            st_rows.append(dict(recognizer=rec, tts_model=src, n_words=len(d), excess=100 * d.mean(),
                                ci_low=100 * lo, ci_high=100 * hi, excludes_0=(lo > 0) or (hi < 0)))
    print("\n=== excess minor->major (TTS - NST), paired over matched minor words, 95% bootstrap CI (percentage points)")
    print(pd.DataFrame(st_rows).round(1).to_string(index=False))

    pr_rows = []
    srcs = sorted(tts["source"].unique())
    for rec in sorted(tts["recognizer"].unique()):
        x = wl.loc[rec] if rec in wl.index.get_level_values(0) else None
        if x is None:
            continue
        piv = x.unstack(0)
        for k, a_ in enumerate(srcs):
            for b_ in srcs[k + 1:]:
                if a_ not in piv or b_ not in piv:
                    continue
                pair = piv[[a_, b_]].dropna()
                n01 = int(((pair[a_] == 0) & (pair[b_] == 1)).sum())
                n10 = int(((pair[a_] == 1) & (pair[b_] == 0)).sum())
                p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else float("nan")
                pr_rows.append(dict(recognizer=rec, A=a_, B=b_, n_words=len(pair),
                                    A_pull=100 * pair[a_].mean(), B_pull=100 * pair[b_].mean(),
                                    only_A=n10, only_B=n01, mcnemar_p=p))
    print("\n=== TTS models compared on the SAME minor words (all words): minor->major %, exact McNemar test")
    print(pd.DataFrame(pr_rows).round({"A_pull": 1, "B_pull": 1}).to_string(index=False))

    trans = (tts[tts["minor"] & tts["measurable"]].assign(heard=lambda d: d["hl"].replace("", "<del>"))
             .groupby(["recognizer", "source", "gdef", "major_def", "heard"]).size().rename("n").reset_index())
    trans.to_csv(f"{args.out_prefix}_minor_transitions.csv", index=False)
    res.to_csv(f"{args.out_prefix}_summary.csv")
    ex.to_csv(f"{args.out_prefix}_excess.csv", index=False)
    print(f"\nwrote {args.out_prefix}_summary.csv, _excess.csv, _minor_transitions.csv, _lexicon_distribution.csv")


if __name__ == "__main__":
    main()
