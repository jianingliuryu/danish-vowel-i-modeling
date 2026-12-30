"""Experiment 2 evaluated like the G2P models: metrics, error analysis and patterns.

Every TTS model, heard through a phone recogniser, is treated as a classifier that assigns a
realisation to each written <i>. It is scored with the same metrics as the CNN (accuracy,
macro-F1, per-class precision/recall/F1), on the same targets, at label levels that the audio
can resolve:
  quality     vowel quality only: length, stoed and [i]/[I] merged   (main comparison)
  quality_ih  vowel quality, but [i] and [I] kept apart
The recognisers cannot hear length or stoed reliably (NST control), so full CNN labels are not
used for TTS; the CNN is re-scored at the same levels so the numbers are comparable. Human read
speech (NST) scored with the same recogniser is reported as the ceiling a recogniser allows.

Outputs in --out:
  task 2  metrics.csv, per_class.csv, confusion.csv
  task 1  errors_by_group.csv, consensus_targets.csv, consensus_summary.csv, error_contexts.csv,
          error_overlap.csv
  task 3  transitions_all.csv, transitions_main.csv, transitions_cnn_vs_tts.csv,
          consistency_bins.csv, modal_nonmodal.csv, fisher_contexts.csv, case_Csk.csv
          (the consistency analysis of the CNN paper, repeated for the TTS models)

"consensus_danpass" = majority vote of the four DanPASS recognisers (used for the metrics).
Words with several listed pronunciations: a prediction that matches ANY of them counts as
correct, for the TTS models, NST and the CNN alike (as in the lexicon evaluation).
A "consensus error" = at least --min-agree of the four hear the same non-dictionary vowel; it
is the most reliable sign of a TTS error that the data allow without human listening.

Run from /work/ATDL_2/PP:
    python danpass_phone_recognizer/eval_tts_classification.py \
        --cnn <folder>/03_all_predictions_with_consistency.csv
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_majority import leftclass_right3, make_label_fn, nth_i_index  # noqa: E402

pd.set_option("display.width", 230)
pd.set_option("display.max_rows", 400)
DANPASS_RECS = ["danpass_roest", "danpass_xlsr", "danpass_xlsr_lora", "danpass_xlsr_nst_lora"]
SPECIAL = {"palatal_marker", "silent", "j", ""}
LEVELS = {"quality": False, "quality_ih": True}          # level -> keep [I] apart?


# ----------------------------------------------------------------------------- labels
def coarse(label, split_ih: bool) -> str:
    s = unicodedata.normalize("NFC", str(label)).strip().strip("[]").strip()
    if s in SPECIAL:
        return s
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c) and c not in "ːˑˀʔ")[:1]
    if not split_ih and s == "ɪ":
        s = "i"
    return s


def heard(cat, hyp, split_ih: bool) -> str:
    cat = str(cat)
    if cat == "deleted":
        return "DEL"
    if cat == "consonant":
        return "C"
    return coarse(hyp, split_ih)


# ----------------------------------------------------------------------------- data
def load_major(lex_path, min_types, min_share):
    lab = make_label_fn("full", merge_ih=False)
    lex = pd.read_csv(lex_path, low_memory=False).dropna(subset=["word", "i_index", "gold_label"])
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
    ok = first[(first["tot"] >= min_types) & (first["n"] > second) & (first["n"] / first["tot"] > min_share)]
    return lex, ok["lab"]


def load_targets(path, lex):
    t = pd.read_csv(path, low_memory=False)
    src_idx = dict(zip(lex["source_id"].astype(str), lex["i_index"])) if "source_id" in lex else {}
    sids = t["source_id"].astype(str) if "source_id" in t else pd.Series([""] * len(t))
    t["i_index"] = [src_idx.get(s, nth_i_index(str(w), int(o or 1))) for s, w, o in zip(sids, t["word"], t["occ"])]
    t = t.dropna(subset=["i_index"]).copy()
    t["ctx"] = [leftclass_right3(str(w), int(i)) for w, i in zip(t["word"], t["i_index"])]
    for k in ("occ", "variant"):
        t[k] = pd.to_numeric(t[k], errors="coerce").fillna(0).astype(int)
    t["i_index"] = t["i_index"].astype(int)
    cols = ["item_id", "occ", "variant", "ctx", "i_index"] + (["source_id"] if "source_id" in t else [])
    acc = {}
    if "gold_label" in t:          # every listed pronunciation of this <i> counts as correct
        for k, g in t.groupby(["item_id", "occ"])["gold_label"]:
            acc[k] = frozenset(str(x) for x in g.dropna())
    return t[cols].drop_duplicates(["item_id", "occ", "variant"]), acc


IH_ACCEPTS_E = False      # set from --ih-accepts-e


def accept_variants(s, acc):
    """If the prediction equals any listed pronunciation of the target, count it as correct
    (gold := prediction), as in the lexicon evaluation; otherwise keep the scored gold.
    With --ih-accepts-e, a dictionary [I] also counts as correct when [e] is heard (quality level):
    the dictionary's unstressed [I] is heard as [i] or [e] even in human speech."""
    if "gold_orig_quality" not in s:
        for lvl in LEVELS:
            s[f"gold_orig_{lvl}"] = s[f"gold_{lvl}"]
    for lvl, split in LEVELS.items():
        ok = [p in {coarse(x, split) for x in acc.get((i, o), ())}
              for p, i, o in zip(s[f"pred_{lvl}"], s["item_id"], s["occ"])]
        ok = np.asarray(ok, dtype=bool)
        if IH_ACCEPTS_E and lvl == "quality":
            ok |= (s["gold_orig_quality_ih"].to_numpy() == "ɪ") & np.isin(s["pred_quality"].to_numpy(), ["i", "e"])
        s.loc[ok, f"gold_{lvl}"] = s.loc[ok, f"pred_{lvl}"]
    return s


def load_scores(path, info, condition=None, min_phones=0, stress="all"):
    s = pd.read_csv(path, keep_default_na=False, low_memory=False)
    s["target_err"] = pd.to_numeric(s["target_err"], errors="coerce")
    s = s[s["target_err"].notna()].copy()
    if stress == "stressed":
        s = s[s["stress"].astype(str) == "stressed"]
    if condition:
        s = s[s["condition"] == condition]
    if min_phones:
        s = s[pd.to_numeric(s["n_gold"], errors="coerce") >= min_phones]
    for k in ("occ", "variant"):
        s[k] = pd.to_numeric(s[k], errors="coerce").fillna(0).astype(int)
    s = s.merge(info, on=["item_id", "occ", "variant"], how="left")
    s["is_proper"] = s["is_proper"].astype(str).str.lower().isin(["true", "1"])
    return s


def add_labels(s, major, gold_col="gold_label", pred_fn=None):
    for lvl, split in LEVELS.items():
        s[f"gold_{lvl}"] = s[gold_col].map(lambda x: coarse(x, split))
        s[f"pred_{lvl}"] = pred_fn(s, split)
    full = make_label_fn("full", merge_ih=False)
    s["major_full"] = s["ctx"].map(major)
    s["major_q"] = s["major_full"].map(lambda x: coarse(x, False) if isinstance(x, str) else "")
    gfull = s[gold_col].map(full)
    s["status"] = np.where(s["major_full"].isna(), "no_clear_context",
                           np.where(gfull == s["major_full"], "major", "minor"))
    # measurable minor: differs from the major value in vowel quality
    s.loc[(s["status"] == "minor") & (s["gold_quality"] == s["major_q"]), "status"] = "minor_not_measurable"
    return s


# ----------------------------------------------------------------------------- metrics
def score(y_true, y_pred, labels):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return dict(n=len(y_true), accuracy=float((y_true == y_pred).mean()) if len(y_true) else np.nan,
                macro_F1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
                weighted_F1=f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))


SUBSETS = {
    "all": lambda d: d.index == d.index,
    "stressed": lambda d: d["stress"].astype(str) == "stressed",
    "unstressed": lambda d: d["stress"].astype(str) == "unstressed",
    "major": lambda d: d["status"] == "major",
    "minor (measurable)": lambda d: d["status"] == "minor",
    "proper nouns": lambda d: d["is_proper"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tts", default="pr_full/v2_len/file_scores.csv")
    ap.add_argument("--nst", default="pr_nst/v2_len/file_scores.csv")
    ap.add_argument("--cnn", default=None, help="CNN out-of-fold predictions (03_all_predictions_with_consistency.csv)")
    ap.add_argument("--lexicon", default="data/lexicon/final_labeled_dataset.csv")
    ap.add_argument("--targets", default="full_set/full_targets.csv")
    ap.add_argument("--min-types", type=int, default=5)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--min-agree", type=int, default=3, help="DanPASS recognisers that must agree for a consensus")
    ap.add_argument("--min-main", type=int, default=5, help="errors for a transition to count as 'main'")
    ap.add_argument("--stress", choices=["all", "stressed"], default="all",
                    help="'stressed' restricts every analysis to stressed targets (no dictionary [I] there)")
    ap.add_argument("--ih-accepts-e", action="store_true",
                    help="count dictionary [I] as correct when [i] or [e] is heard (vowel-quality level)")
    ap.add_argument("--out", default="pr_full/v2_len/eval_cls")
    args = ap.parse_args()
    global IH_ACCEPTS_E
    IH_ACCEPTS_E = args.ih_accepts_e
    print(f"settings: stress={args.stress}, ih_accepts_e={args.ih_accepts_e}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lex, major = load_major(args.lexicon, args.min_types, args.min_share)
    info, acc = load_targets(args.targets, lex)
    print(f"targets with more than one listed pronunciation: {sum(len(v) > 1 for v in acc.values())}")
    pred_heard = lambda d, split: [heard(c, h, split) for c, h in zip(d["target_cat"], d["target_hyp"])]

    tts = accept_variants(add_labels(load_scores(args.tts, info, stress=args.stress), major, pred_fn=pred_heard), acc)
    nst = accept_variants(add_labels(load_scores(args.nst, info, condition="nst_sent", min_phones=5,
                                                 stress=args.stress), major, pred_fn=pred_heard), acc)
    key = ["item_id", "occ"]
    n_combo = tts.groupby(["tts_model", "recognizer"]).ngroups
    common = tts.groupby(key).size()
    common = set(common[common == n_combo].index)               # targets scored in every combination
    tts = tts[[k in common for k in zip(tts["item_id"], tts["occ"])]].copy()
    print(f"TTS: {len(common)} scorable targets present in all {n_combo} TTS x recogniser combinations")

    # ---------- CNN predictions on the same targets
    cnn_t = None
    if args.cnn:
        c = pd.read_csv(args.cnn, low_memory=False)
        base = tts.drop_duplicates(key)[key + ["word", "gold_label", "stress", "is_proper", "ctx", "i_index"]
                                        + (["source_id"] if "source_id" in tts else [])].copy()
        # all CNN rows of the same word and occurrence of i (one row per listed pronunciation)
        c["wkey"] = c["word"].astype(str).str.casefold()
        c["occ"] = pd.to_numeric(c["i_occurrence"], errors="coerce").fillna(1).astype(int)
        base["wkey"] = base["word"].astype(str).str.casefold()
        m = base.merge(c[["wkey", "occ", "gold_label", "prediction"]].rename(columns={"gold_label": "cnn_gold"}),
                       on=["wkey", "occ"], how="inner")
        full = make_label_fn("full", merge_ih=False)
        m["gold_match"] = m["cnn_gold"].map(full) == m["gold_label"].map(full)
        no_match = m.groupby(key)["gold_match"].any()
        print(f"CNN: matched {len(no_match)} TTS targets; {int((~no_match).sum())} of them have no CNN row "
              f"with the same gold label (should be ~0; otherwise the CNN file uses old labels)")
        m = m.sort_values("gold_match", ascending=False).drop_duplicates(key)
        cnn_t = accept_variants(add_labels(m, major, pred_fn=lambda d, split: d["prediction"].map(
            lambda x: coarse(x, split))), acc)
        keep = set(zip(cnn_t["item_id"], cnn_t["occ"]))
        tts = tts[[k in keep for k in zip(tts["item_id"], tts["occ"])]].copy()
        print(f"evaluation set: {len(keep)} targets with TTS output for all combinations and a CNN prediction")
        # sanity check: CNN on the whole lexicon at its own (full) labels
        full = make_label_fn("full", merge_ih=False)
        allc = c.dropna(subset=["gold_label", "prediction"])
        allc = allc.assign(g=allc["gold_label"].map(full), p=allc["prediction"].map(full))
        anyok = allc.groupby(["wkey", "occ"])["g"].transform(lambda x: [set(x)] * len(x))
        print(f"CNN on all {len(allc)} lexicon rows, full labels: accuracy "
              f"{(allc['g'] == allc['p']).mean():.3f} (exact row label), "
              f"{pd.Series([p in a for p, a in zip(allc['p'], anyok)]).mean():.3f} (any listed pronunciation)")

    # ---------- consensus of the four DanPASS recognisers per TTS target
    dp = tts[tts["recognizer"].isin(DANPASS_RECS)]
    cons_rows = []
    for (tm, item, occ), g in dp.groupby(["tts_model", "item_id", "occ"], sort=False):
        r0 = g.iloc[0]
        row = dict(tts_model=tm, item_id=item, occ=occ, word=r0["word"], ctx=r0["ctx"], i_index=r0["i_index"],
                   gold_label=r0["gold_label"], stress=r0["stress"], is_proper=r0["is_proper"],
                   status=r0["status"], major_full=r0["major_full"], major_q=r0["major_q"])
        for lvl in LEVELS:
            votes = Counter(g[f"pred_{lvl}"])
            lab_, n_ = votes.most_common(1)[0]
            row[f"gold_{lvl}"] = r0[f"gold_orig_{lvl}"]
            row[f"pred_{lvl}"] = lab_            # majority vote of the four recognisers
            row[f"agree_{lvl}"] = n_             # how many of them heard it
        for rec in DANPASS_RECS:
            h = g.loc[g["recognizer"] == rec, "pred_quality"]
            row[f"heard_{rec}"] = h.iloc[0] if len(h) else ""
        cons_rows.append(row)
    cons = accept_variants(pd.DataFrame(cons_rows), acc)
    cons["recognizer"] = "consensus_danpass"

    # ---------- task 2: metrics
    systems = []
    for (tm, rec), g in tts.groupby(["tts_model", "recognizer"]):
        systems.append(("TTS", tm, rec, g))
    for tm, g in cons.groupby("tts_model"):
        systems.append(("TTS", tm, "consensus_danpass", g))
    tts_items = set(zip(tts["item_id"], tts["occ"]))
    for rec, g in nst.groupby("recognizer"):
        systems.append(("NST human", "-", rec, g))
    if cnn_t is not None:
        systems.append(("CNN", "-", "-", cnn_t))
        nst_items = set(zip(nst["item_id"], nst["occ"]))
        systems.append(("CNN (NST words)", "-", "-",
                        cnn_t[[k in nst_items for k in zip(cnn_t["item_id"], cnn_t["occ"])]]))

    met_rows, cls_rows, conf_rows = [], [], []
    for lvl in LEVELS:
        labels = sorted(set(cnn_t[f"gold_{lvl}"]) if cnn_t is not None else set(tts[f"gold_{lvl}"]))
        for kind, tm, rec, g in systems:
            for sub, f in SUBSETS.items():
                gs = g[f(g)]
                if not len(gs):
                    continue
                yt, yp = gs[f"gold_{lvl}"].to_numpy(), gs[f"pred_{lvl}"].to_numpy()
                met_rows.append(dict(level=lvl, system=kind, tts_model=tm, recognizer=rec, subset=sub,
                                     **score(yt, yp, labels)))
                if sub == "all":
                    p, r_, f1, sup = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
                    for L, a, b, cc, s_ in zip(labels, p, r_, f1, sup):
                        cls_rows.append(dict(level=lvl, system=kind, tts_model=tm, recognizer=rec, label=L,
                                             precision=a, recall=b, f1=cc, support=int(s_)))
                    plabs = labels + sorted(set(yp) - set(labels))
                    cm = confusion_matrix(yt, yp, labels=plabs)
                    for i, gl in enumerate(plabs):
                        for j, pl in enumerate(plabs):
                            if cm[i, j]:
                                conf_rows.append(dict(level=lvl, system=kind, tts_model=tm, recognizer=rec,
                                                      gold=gl, pred=pl, n=int(cm[i, j])))
    met = pd.DataFrame(met_rows)
    met.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(cls_rows).round(3).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(out / "confusion.csv", index=False)

    show = met[(met["level"] == "quality") & (met["subset"].isin(["all", "stressed", "minor (measurable)"]))]
    piv = show.pivot_table(index=["system", "tts_model", "recognizer"], columns="subset",
                           values=["accuracy", "macro_F1", "weighted_F1"]).round(3)
    print("\n=== TASK 2: accuracy and macro-F1, vowel-quality level ([i]=[I], no length/stoed)")
    print(piv.to_string())
    show2 = met[(met["level"] == "quality_ih") & (met["subset"] == "all")]
    print("\n=== same, [i] and [I] kept apart (all targets)")
    print(show2.set_index(["system", "tts_model", "recognizer"])[["n", "accuracy", "macro_F1"]].round(3).to_string())

    # ---------- task 1: error analysis
    def err_groups(g, kind, tm, rec):
        e = g["gold_quality"] != g["pred_quality"]
        res = []
        for col in ["stress", "is_proper", "status"]:
            for v, gg in g.groupby(col):
                res.append(dict(system=kind, tts_model=tm, recognizer=rec, factor=col, value=str(v),
                                n=len(gg), error_rate=float(e[gg.index].mean())))
        return res
    eg = []
    for kind, tm, rec, g in systems:
        if kind == "CNN (NST words)":
            continue
        eg += err_groups(g.reset_index(drop=True), kind, tm, rec)
    eg = pd.DataFrame(eg)
    eg.round(3).to_csv(out / "errors_by_group.csv", index=False)
    print("\n=== TASK 1a: error rate (vowel quality) by status of the word, DanPASS consensus and CNN")
    sel = eg[(eg["factor"] == "status") & (eg["recognizer"].isin(["consensus_danpass", "-"]))]
    print(sel.pivot_table(index=["system", "tts_model"], columns="value", values="error_rate").round(3).to_string())

    cons["robust_error"] = (cons["agree_quality"] >= args.min_agree) & (cons["pred_quality"] != cons["gold_quality"])
    cons["towards_major"] = cons["robust_error"] & (cons["pred_quality"] == cons["major_q"])
    # NST: share of NST tokens x DanPASS recognisers heard as the dictionary vowel, per word
    nst_dp = nst[nst["recognizer"].isin(DANPASS_RECS)]
    nst_ok = (nst_dp.assign(ok=nst_dp["gold_quality"] == nst_dp["pred_quality"])
              .groupby(key)["ok"].mean().rename("nst_correct_share"))
    cons = cons.merge(nst_ok, left_on=key, right_index=True, how="left")
    if cnn_t is not None:
        cons = cons.merge(cnn_t[key + ["pred_quality"]].rename(columns={"pred_quality": "cnn_pred_quality"}),
                          on=key, how="left")
        cons["cnn_error"] = cons["cnn_pred_quality"] != cons["gold_quality"]
        cons["same_error_as_cnn"] = cons["robust_error"] & (cons["cnn_pred_quality"] == cons["pred_quality"])
    cons.to_csv(out / "consensus_targets.csv", index=False)

    srows = []
    for tm, g in cons.groupby("tts_model"):
        re_ = g[g["robust_error"]]
        r = dict(tts_model=tm, targets=len(g), consensus_coverage=(g["agree_quality"] >= args.min_agree).mean(),
                 robust_error_rate=g["robust_error"].mean(),
                 robust_error_rate_major=g.loc[g["status"] == "major", "robust_error"].mean(),
                 robust_error_rate_minor=g.loc[g["status"] == "minor", "robust_error"].mean(),
                 towards_major_share_of_errors=re_["towards_major"].mean() if len(re_) else np.nan,
                 errors_where_humans_ok=((re_["nst_correct_share"] >= 0.75).sum()),
                 errors_with_nst=re_["nst_correct_share"].notna().sum())
        if cnn_t is not None:
            r.update(cnn_also_wrong=re_["cnn_error"].mean() if len(re_) else np.nan,
                     cnn_same_error=re_["same_error_as_cnn"].mean() if len(re_) else np.nan,
                     cnn_error_rate_all=g["cnn_error"].mean())
        srows.append(r)
    summ = pd.DataFrame(srows)
    summ.round(3).to_csv(out / "consensus_summary.csv", index=False)
    print(f"\n=== TASK 1b: consensus errors (>= {args.min_agree} of 4 DanPASS recognisers hear the same "
          "non-dictionary vowel)")
    print(summ.round(3).to_string(index=False))

    ctx_rows = []
    for (tm, ctx), g in cons[cons["ctx"].notna()].groupby(["tts_model", "ctx"]):
        re_ = g[g["robust_error"]]
        if not len(re_):
            continue
        tr = Counter(f"{a} → {b}" for a, b in zip(re_["gold_quality"], re_["pred_quality"])).most_common(1)[0]
        ctx_rows.append(dict(tts_model=tm, ctx=ctx, major_q=g["major_q"].iloc[0], targets=len(g),
                             robust_errors=len(re_), error_rate=len(re_) / len(g),
                             top_transition=tr[0], top_transition_n=tr[1],
                             examples=", ".join(re_["word"].astype(str).head(10))))
    ctxd = pd.DataFrame(ctx_rows).sort_values(["tts_model", "robust_errors"], ascending=[True, False])
    ctxd.round(3).to_csv(out / "error_contexts.csv", index=False)
    print("\n=== TASK 1c: contexts with most consensus errors (top 8 per TTS model)")
    print(ctxd.groupby("tts_model").head(8).round(3).to_string(index=False))

    sets = {tm: set(zip(g.loc[g["robust_error"], "item_id"], g.loc[g["robust_error"], "occ"]))
            for tm, g in cons.groupby("tts_model")}
    if cnn_t is not None:
        sets["CNN"] = set(zip(cnn_t.loc[cnn_t["gold_quality"] != cnn_t["pred_quality"], "item_id"],
                              cnn_t.loc[cnn_t["gold_quality"] != cnn_t["pred_quality"], "occ"]))
    names = list(sets)
    ov = []
    for a in names:
        for b in names:
            if a < b:
                inter = len(sets[a] & sets[b])
                ov.append(dict(A=a, B=b, errors_A=len(sets[a]), errors_B=len(sets[b]), both=inter,
                               jaccard=inter / max(1, len(sets[a] | sets[b]))))
    ov = pd.DataFrame(ov)
    ov.round(3).to_csv(out / "error_overlap.csv", index=False)
    print("\n=== TASK 1d: overlap of error sets (vowel quality; TTS = consensus errors)")
    print(ov.round(3).to_string(index=False))

    # ---------- task 3: transition patterns in the format of the CNN analysis (08/09)
    def transitions(g, system):
        g = g[g["ctx"].notna()].copy()
        g["err"] = g["gold_quality"] != g["pred_quality"]
        if "robust_error" in g:                                  # TTS consensus: only reliable errors
            g["err"] = g["robust_error"]
        gold_n = g.groupby(["ctx", "gold_quality"]).size().rename("n_gold_rows")
        e = g[g["err"]]
        rows = []
        for (ctx, gl, pl), gg in e.groupby(["ctx", "gold_quality", "pred_quality"]):
            tw = (gg["pred_quality"] == gg["major_q"]) & (gg["status"] == "minor")
            rows.append(dict(system=system, leftclass_right3=ctx, gold_norm=gl, prediction_norm=pl,
                             dominant=gg["major_q"].iloc[0], n_transition_errors=len(gg),
                             n_error_words=gg["word"].astype(str).str.casefold().nunique(),
                             examples=", ".join(gg["word"].astype(str).head(12)),
                             n_towards_dominant=int(tw.sum()), n_gold_rows=int(gold_n.loc[(ctx, gl)]),
                             transition=f"{gl} → {pl}"))
        d = pd.DataFrame(rows)
        if len(d):
            d["transition_error_rate"] = d["n_transition_errors"] / d["n_gold_rows"]
            d["towards_dominant_rate_among_transition_errors"] = d["n_towards_dominant"] / d["n_transition_errors"]
        return d
    trs = [transitions(g, f"TTS {tm}") for tm, g in cons.groupby("tts_model")]
    if cnn_t is not None:
        trs.append(transitions(cnn_t, "CNN"))
    tr = pd.concat(trs, ignore_index=True)
    tr.round(3).to_csv(out / "transitions_all.csv", index=False)
    main_tr = tr[tr["n_transition_errors"] >= args.min_main].sort_values(
        ["system", "n_transition_errors"], ascending=[True, False])
    main_tr.round(3).to_csv(out / "transitions_main.csv", index=False)
    print(f"\n=== TASK 3a: main transitions (>= {args.min_main} errors), top 10 per system")
    print(main_tr.groupby("system").head(10)[["system", "leftclass_right3", "transition", "dominant",
                                              "n_transition_errors", "transition_error_rate",
                                              "towards_dominant_rate_among_transition_errors", "examples"]]
          .round(3).to_string(index=False))
    if cnn_t is not None:
        k3 = ["leftclass_right3", "gold_norm", "prediction_norm"]
        cmain = main_tr[main_tr["system"] == "CNN"].set_index(k3)
        rows = []
        for sysname, g in main_tr[main_tr["system"] != "CNN"].groupby("system"):
            gi = g.set_index(k3)
            both = gi.index.intersection(cmain.index)
            rows.append(dict(system=sysname, tts_main=len(gi), cnn_main=len(cmain), shared=len(both),
                             shared_transitions="; ".join(f"{c} {a}→{b}" for c, a, b in list(both)[:15])))
        cmp_ = pd.DataFrame(rows)
        cmp_.to_csv(out / "transitions_cnn_vs_tts.csv", index=False)
        print("\n=== TASK 3b: main transitions shared between the CNN and each TTS model")
        print(cmp_.to_string(index=False))

    # ---------- task 3c: the CNN paper's consistency analysis, repeated for TTS (vowel-quality level)
    # Cons(c, l) = share of lexical types in context c with pronunciation l, from the whole lexicon,
    # leaving out the word's own type (the TTS models were not trained on our split, so there are no
    # folds; leave-one-out mimics out-of-fold estimation). Same definitions as the CNN paper:
    # dominant = unique argmax with >= min_types types; nonmodal = gold != dominant;
    # towards-dominant = nonmodal error predicted as the dominant value.
    from scipy.stats import fisher_exact
    qlex = lex.assign(wkey=lex["word"].str.casefold(), q=lex["gold_label"].map(lambda x: coarse(x, False)))
    qtypes = qlex.drop_duplicates(["wkey", "i_index", "q"])
    counts = {c: dict(zip(g["q"], g["n"])) for c, g in
              qtypes.groupby(["ctx", "q"]).size().rename("n").reset_index().groupby("ctx")}
    own = set(zip(qtypes["wkey"], qtypes["i_index"], qtypes["q"]))

    def consistency_rows(g):
        g = g[g["ctx"].notna()].copy()
        wk = g["word"].astype(str).str.casefold()
        out_rows = []
        g = g[g["i_index"].notna()]
        wk = wk[g.index]
        for c, w, ii, y, p_ in zip(g["ctx"], wk, g["i_index"], g["gold_quality"], g["pred_quality"]):
            cnt = dict(counts.get(c, {}))
            if (w, int(ii), y) in own and cnt.get(y, 0) > 0:
                cnt[y] -= 1
            n_c = sum(cnt.values())
            top = sorted(cnt.items(), key=lambda kv: -kv[1])
            unique = len(top) > 0 and top[0][1] > 0 and (len(top) == 1 or top[0][1] > top[1][1])
            dom = top[0][0] if unique else None
            elig = unique and n_c >= args.min_types
            out_rows.append((c, n_c and cnt.get(y, 0) / n_c, n_c and cnt.get(p_, 0) / n_c, dom, elig))
        cdf = pd.DataFrame(out_rows, columns=["ctx_", "cons_gold", "cons_pred", "dominant", "eligible"], index=g.index)
        g = g.join(cdf)
        g["error"] = g["gold_quality"] != g["pred_quality"]
        g["nonmodal"] = g["eligible"] & (g["gold_quality"] != g["dominant"])
        g["modal"] = g["eligible"] & (g["gold_quality"] == g["dominant"])
        g["towards_dominant"] = g["nonmodal"] & g["error"] & (g["pred_quality"] == g["dominant"])
        return g

    analysed = []
    if cnn_t is not None:
        analysed.append(("CNN", "-", cnn_t))
    for tm, g in cons.groupby("tts_model"):
        analysed.append((f"TTS {tm}", "majority vote of 4 DanPASS", g))
    for (tm, rec), g in tts[tts["recognizer"].isin(DANPASS_RECS)].groupby(["tts_model", "recognizer"]):
        analysed.append((f"TTS {tm}", rec, g))
    for rec, g in nst[nst["recognizer"].isin(DANPASS_RECS)].groupby("recognizer"):
        analysed.append(("NST human", rec, g))

    bins = [0, .2, .4, .6, .8, 1.0001]
    blab = ["0-.20", ".20-.40", ".40-.60", ".60-.80", ".80-1.00"]
    bin_rows, mn_rows, fis_rows, csk_rows = [], [], [], []
    for sysname, rec, g in analysed:
        g = consistency_rows(g)
        g["bin"] = pd.cut(g["cons_gold"].astype(float), bins, labels=blab, right=False)
        for b, gb in g.groupby("bin", observed=False):
            bin_rows.append(dict(system=sysname, recognizer=rec, consistency=b, n=len(gb),
                                 errors=int(gb["error"].sum()), error_rate=gb["error"].mean() if len(gb) else np.nan))
        nm, mo = g[g["nonmodal"]], g[g["modal"]]
        nm_err = nm[nm["error"]]
        mn_rows.append(dict(system=sysname, recognizer=rec, n_modal=len(mo), modal_error_rate=mo["error"].mean(),
                            n_nonmodal=len(nm), nonmodal_error_rate=nm["error"].mean(),
                            ratio=nm["error"].mean() / mo["error"].mean() if mo["error"].mean() else np.nan,
                            nonmodal_errors=len(nm_err), towards_dominant=int(nm_err["towards_dominant"].sum()),
                            towards_dominant_share=nm_err["towards_dominant"].mean() if len(nm_err) else np.nan,
                            mean_cons_pred_minus_gold=(g["cons_pred"] - g["cons_gold"]).mean()))
        # Fisher per context: error rate nonmodal vs modal, Benjamini-Hochberg
        ps = []
        for c, gc in g[g["eligible"]].groupby("ctx"):
            a = gc[gc["nonmodal"]]; b = gc[gc["modal"]]
            if len(a) >= 5 and len(b) >= 5:
                t2 = [[int(a["error"].sum()), len(a) - int(a["error"].sum())],
                      [int(b["error"].sum()), len(b) - int(b["error"].sum())]]
                ps.append((c, len(a), a["error"].mean(), len(b), b["error"].mean(),
                           fisher_exact(t2, alternative="greater")[1]))
        if ps:
            f = pd.DataFrame(ps, columns=["ctx", "n_nonmodal", "nonmodal_error_rate", "n_modal", "modal_error_rate", "p"])
            f = f.sort_values("p").reset_index(drop=True)
            m_ = len(f)
            f["q_bh"] = (f["p"] * m_ / (np.arange(m_) + 1))[::-1].cummin()[::-1].clip(upper=1)
            f.insert(0, "recognizer", rec); f.insert(0, "system", sysname)
            fis_rows.append(f)
        cs = g[g["ctx"] == "C@sk"]
        if len(cs):
            nme = cs[cs["nonmodal"] & cs["error"]]
            csk_rows.append(dict(system=sysname, recognizer=rec, dominant=cs["dominant"].iloc[0],
                                 modal_n=int(cs["modal"].sum()), modal_errors=int((cs["modal"] & cs["error"]).sum()),
                                 nonmodal_n=int(cs["nonmodal"].sum()), nonmodal_errors=len(nme),
                                 towards_dominant=int(nme["towards_dominant"].sum()),
                                 transitions="; ".join(f"{k} {v}" for k, v in
                                                       Counter(f"{a}→{b}" for a, b in zip(nme["gold_quality"], nme["pred_quality"])).most_common(6))))
    binsd = pd.DataFrame(bin_rows); mnd = pd.DataFrame(mn_rows)
    fis = pd.concat(fis_rows, ignore_index=True) if fis_rows else pd.DataFrame()
    cskd = pd.DataFrame(csk_rows)
    binsd.round(3).to_csv(out / "consistency_bins.csv", index=False)
    mnd.round(3).to_csv(out / "modal_nonmodal.csv", index=False)
    fis.round(5).to_csv(out / "fisher_contexts.csv", index=False)
    cskd.to_csv(out / "case_Csk.csv", index=False)
    main_sys = lambda d: d[d["recognizer"].isin(["-", "majority vote of 4 DanPASS"]) | (d["system"] == "NST human")]
    print("\n=== TASK 3c: error rate by context-conditioned gold consistency (vowel quality, leave-one-out)")
    print(main_sys(binsd).pivot_table(index=["system", "recognizer"], columns="consistency", values="error_rate",
                                      observed=False).reindex(columns=blab).round(3).to_string())
    print("\n=== TASK 3d: modal vs nonmodal, and towards-dominant share of nonmodal errors")
    print(main_sys(mnd).round(3).to_string(index=False))
    if len(fis):
        sig = (fis.assign(sig=fis["q_bh"] < .05).groupby(["system", "recognizer"])
               .agg(contexts=("ctx", "size"), significant=("sig", "sum")).reset_index())
        print("\n=== TASK 3e: contexts where nonmodal items have a higher error rate (Fisher, BH q < .05)")
        print(main_sys(sig).to_string(index=False))
    if len(cskd):
        print("\n=== TASK 3f: case study C@sk")
        print(main_sys(cskd).to_string(index=False))
    print(f"\nwrote all tables to {out}/")


if __name__ == "__main__":
    main()
