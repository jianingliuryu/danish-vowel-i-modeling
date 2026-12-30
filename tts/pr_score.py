"""
pr_score.py - benchmark phone recognizers against the dictionary transcriptions.

For every file: normalize the dictionary IPA (pilot_words.csv) and the recognizer
output to the same broad phone set, align them, and score:
  PER_all        phone error rate over the whole word
  PER_nontarget  same, but without the target <i> vowel  -> main selection metric
  target         which vowel the recognizer heard at the target position

Alignment is "fitting": phones the recognizer outputs before/after the word are free,
so the carrier sentence and trailing TTS noise are not counted as errors.

Selection rule (avoid circularity): choose the recognizer on PER_nontarget and on
target accuracy in the MAJOR cells (A, B) only. The minor cells (C, D) are what the
TTS study measures, so they must not decide which recognizer we trust.

Usage:
  python pr_score.py --pred pr/*.csv --words pilot_words.csv --out pr/benchmark
  python pr_score.py ... --keep_length      # also distinguish long vs short vowels
"""
import argparse, glob, os, unicodedata

import pandas as pd

# ---------------------------------------------------------------- normalization
DROP = {"ˈ", "ˌ", "͡", "͜", "ʰ", "ˀ", "ʔ", "▁", "|", ".", "ˑ",
        "̰",   # combining tilde below = stød/creak in the dictionary
        "̩", "̍", "̯", "̆", "̞", "̝", "̥", "̪", "̹"}
LENGTH = {"ː"}
# Danish dictionary conventions vs. what recognizers tend to output (broad level).
# Check these with a phonetician; they apply to every recognizer equally.
MAP = {
    "ɡ": "k", "g": "k", "b": "p", "d": "t",   # /b d g/ are voiceless unaspirated [p t k] in the dictionary
    "ð": "ɤ",                                  # the dictionary writes soft d as ɤ
    "r": "ʁ", "ɹ": "ʁ", "ʀ": "ʁ", "ɾ": "ʁ",
    "ˢ": "",                                   # t͡s / tˢ  -> t (affricated /t/)
}
MODIFIERS = {"ʲ", "ʷ", "ˠ", "ˤ", "ⁿ", "ˡ", "ʼ"}   # attach to the preceding phone
VOWEL_CHARS = set("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ")


def segments(s, keep_length=False):
    """IPA string -> list of phones (base letter + attached diacritics)."""
    s = unicodedata.normalize("NFD", str(s))
    out = []
    for ch in s:
        if ch.isspace() or ch in DROP or (ch in LENGTH and not keep_length):
            continue
        ch = MAP.get(ch, ch)
        if not ch:
            continue
        if (unicodedata.category(ch) == "Mn" or ch in MODIFIERS or ch in LENGTH) and out:
            out[-1] += ch
        elif unicodedata.category(ch) != "Mn":
            out.append(ch)
    return out


def gold_segments(ipa, keep_length=False, target_token=None):
    """Dictionary IPA '/_ˈ_t͡s_e_l_.../' -> (phones, index of the target vowel among the phones).
    target_token given (full set): the target is that token of the IPA token list.
    Otherwise (pilot, NST, DanPASS): the first vowel after the primary stress mark."""
    toks = [t for t in str(ipa).strip("/").strip("_").split("_") if t]
    segs, target, seen_stress = [], None, False
    for k, t in enumerate(toks):
        if t == "ˈ":
            seen_stress = True
            continue
        t = t.replace("t͡s", "t")                       # affricated /t/ -> t (see MAP: ˢ)
        sub = segments(t, keep_length)
        if target_token is not None:
            if k == target_token and sub:
                target = len(segs) + next((i for i, x in enumerate(sub) if x[0] in VOWEL_CHARS), 0)
        elif target is None and seen_stress and sub and sub[0][0] in VOWEL_CHARS:
            target = len(segs)
        segs.extend(sub)
    return segs, target


def fit_align(g, h):
    """Semi-global alignment: all of g, any substring of h. Returns (edits, pairs)."""
    n, m = len(g), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + (g[i - 1] != h[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
    j = min(range(m + 1), key=lambda k: (D[n][k], -k))
    edits, i, pairs = D[n][j], n, []
    while i > 0:
        if j > 0 and D[i][j] == D[i - 1][j - 1] + (g[i - 1] != h[j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i][j] == D[i - 1][j] + 1:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return edits, pairs[::-1]


def vowel_cat(seg):
    if seg is None:
        return "deleted"
    base = seg[0]
    return f"[{base}]" if base in VOWEL_CHARS or base == "j" else "consonant"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--words", default="pilot_words.csv")
    ap.add_argument("--out", default="pr/benchmark")
    ap.add_argument("--keep_length", action="store_true")
    args = ap.parse_args()

    pred = pd.concat([pd.read_csv(p, keep_default_na=False) for f in args.pred for p in glob.glob(f)],
                     ignore_index=True)
    words = pd.read_csv(args.words).rename(columns={"status": "major_minor"})
    for c, v in [("cell", "X"), ("context", ""), ("occ", 1), ("variant", 0), ("scorable", True),
                 ("stress", ""), ("is_proper", False), ("gold_label", "")]:
        if c not in words:
            words[c] = v
    if "target_token" not in words:
        words["target_token"] = pd.NA
    words = words.drop(columns=[c for c in words.columns if c in pred.columns and c != "item_id"])
    t = pred.merge(words, on="item_id", how="inner")

    rows = []
    for r in t.itertuples():
        tok = None if pd.isna(r.target_token) else int(r.target_token)
        g, tgt = gold_segments(r.ipa, args.keep_length, tok)
        h = segments(r.phones, args.keep_length) if r.status == "ok" else []
        edits, pairs = fit_align(g, h)
        ok_target = bool(r.scorable) and tgt is not None
        if ok_target:
            hyp_at = {gi: (h[hj] if hj is not None else None) for gi, hj in pairs if gi is not None}
            t_seg = hyp_at.get(tgt)
            t_err, t_gold, t_cat = int(t_seg != g[tgt]), g[tgt], vowel_cat(t_seg)
        else:
            t_seg, t_err, t_gold, t_cat = None, float("nan"), "", "n/a"
        rows.append(dict(recognizer=r.recognizer, tts_model=r.tts_model, condition=r.condition,
                         item_id=r.item_id, word=r.word, rep=r.rep, occ=r.occ, variant=r.variant,
                         cell=r.cell, gold_label=r.gold_label, stress=r.stress, is_proper=r.is_proper,
                         status=r.status, gold=" ".join(g), hyp=" ".join(h), n_gold=len(g),
                         edits=edits, target_gold=t_gold, target_hyp=t_seg or "", target_err=t_err,
                         target_cat=t_cat, is_empty=int(len(h) == 0)))
    s = pd.DataFrame(rows)
    # homographs: several dictionary pronunciations -> keep the one closest to what was produced
    key = ["recognizer", "tts_model", "condition", "item_id", "rep", "occ"]
    s = s.sort_values("edits").drop_duplicates(key).sort_index()
    # whole-word measures are counted once per file (first <i>), target measures once per <i>
    s["first_occ"] = s.groupby(["recognizer", "tts_model", "condition", "item_id", "rep"]).occ.transform("min") == s.occ
    os.makedirs(args.out, exist_ok=True)
    s.to_csv(os.path.join(args.out, "file_scores.csv"), index=False)

    def summarize(g):
        w = g[g.first_occ]                                   # one row per audio file
        sc = g[g.target_err.notna()]                         # scorable <i> targets
        wsc = w[w.target_err.notna()]
        major = sc[sc.cell.isin(["A_i_major", "B_e_major"])]
        return dict(
            files=len(w),
            targets=len(sc),
            empty_rate=w.is_empty.mean(),
            PER_all=w.edits.sum() / w.n_gold.sum(),
            PER_nontarget=(wsc.edits - wsc.target_err).sum() / (wsc.n_gold - 1).sum() if len(wsc) else float("nan"),
            target_acc_all=1 - sc.target_err.mean(),        # = 1 - exception rate
            target_acc_major=1 - major.target_err.mean(),  # use this when gold = dictionary (TTS, NST)
            target_acc_A_i=1 - major[major.cell == "A_i_major"].target_err.mean(),
            target_acc_B_e=1 - major[major.cell == "B_e_major"].target_err.mean(),
            target_deleted=(sc.target_cat == "deleted").mean(),
        )

    out_rows = []
    for (rec, cond), g in s.groupby(["recognizer", "condition"]):
        out_rows.append(dict(recognizer=rec, condition=cond, tts_model="ALL", **summarize(g)))
        for tts, gm in g.groupby("tts_model"):
            out_rows.append(dict(recognizer=rec, condition=cond, tts_model=tts, **summarize(gm)))
    summ = pd.DataFrame(out_rows).round(3)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    conf = (s[s.target_err.notna()].groupby(["recognizer", "condition", "cell", "gold_label", "target_cat"]).size()
            .rename("n").reset_index())
    conf.to_csv(os.path.join(args.out, "target_confusion.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== ranking (all TTS models pooled); lower PER_nontarget and higher target_acc_major is better")
    rank = summ[summ.tts_model == "ALL"].sort_values(["condition", "PER_nontarget"])
    print(rank.drop(columns="tts_model").to_string(index=False))

    print("\n=== what each recognizer heard at the target, MAJOR cells only (dictionary gold)")
    maj = s[s.cell.isin(["A_i_major", "B_e_major"])]
    if len(maj):
        print(pd.crosstab([maj.recognizer, maj.gold_label], maj.target_cat).to_string())
    print("\n=== what each recognizer heard at the target, ALL scorable targets")
    sc_ = s[s.target_err.notna()]
    print(pd.crosstab([sc_.recognizer, sc_.gold_label], sc_.target_cat).to_string())
    sc = s[s.target_err.notna()]
    if sc.stress.astype(str).str.len().gt(0).any():
        grp = (sc.groupby(["recognizer", "tts_model", "condition", "stress", "is_proper"])
               .agg(targets=("target_err", "size"), exception_rate=("target_err", "mean")).round(3).reset_index())
        grp.to_csv(os.path.join(args.out, "exceptions_by_group.csv"), index=False)
        print("\n=== exception rate (target vowel differs from dictionary) by stress and proper noun")
        print(grp.to_string(index=False))
        byv = (sc.groupby(["recognizer", "tts_model", "condition", "gold_label"])
               .agg(targets=("target_err", "size"), exception_rate=("target_err", "mean")).round(3).reset_index())
        byv.to_csv(os.path.join(args.out, "exceptions_by_vowel.csv"), index=False)
    print(f"\nwrote {args.out}/summary.csv, target_confusion.csv, file_scores.csv")


if __name__ == "__main__":
    main()
