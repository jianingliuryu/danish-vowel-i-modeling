# -*- coding: utf-8 -*-
"""
5-fold core evaluation (Folds 1-5) for Danish orthographic <i> pronunciation,
STRICTLY ALIGNED to the CNN/Transformer baseline folds in:
  03_all_predictions_with_consistency.csv

Factorial design (Ministral-3 family, all bf16):
  - 8B Base (exact parent of Munin-8B) vs. Munin-8B (Danish SFT-only) vs. 8B Instruct (SFT+RL)
  - 14B Base vs. 14B Instruct (SFT+RL)
Each target is a 9-way multiple-choice question; the prediction is the option letter with the
highest next-token probability (no text is generated). Option order is shuffled per target.

Conditions (--conditions):
  context_kshot        8 demonstrations from the same spelling context (training folds only)
  context_kshot_rules  same, plus a short list of Danish spelling-to-sound tendencies
  balanced_kshot       8 same-context demonstrations, up to half of them minor
  desc_only            label descriptions only, no demonstrations
  (also implemented: random_kshot, desc_with_examples)

Example:
  python eval_ministral3_5fold.py --data ../data/lexicon/final_labeled_dataset.csv \
      --cnn-folds ../02_g2p/cnn/03_all_predictions_with_consistency.csv \
      --out-dir outputs/5fold_aligned --conditions context_kshot context_kshot_rules
Finished output files are skipped and half-finished ones resumed.
"""
import argparse

import gc
import math
import os
import random
import time
import unicodedata

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

# ---------- paths and settings (paths are set from the command line in main()) ----------
DATA_PATH = "final_labeled_dataset.csv"
CNN_FOLD_PATH = "03_all_predictions_with_consistency.csv"
OUT_DIR = "outputs/5fold_aligned"

K_SHOT = 8
SHUFFLE_OPTIONS = True
SEED = 42
SAVE_EVERY_BATCHES = 5
PRECISION = "bf16"

FOLDS_TO_RUN = [1, 2, 3, 4, 5]
CONDITIONS_TO_RUN = ["context_kshot", "context_kshot_rules"]

# (model_id, tag, batch_size, disable_think, force_plain)
MODELS_TO_RUN = [
    ("mistralai/Ministral-3-8B-Base-2512",           "ministral3_8b_base",  32, False, True),
    ("danish-foundation-models/munin-ministral3-8B", "munin_ministral3_8b", 32, True,  False),
    ("mistralai/Ministral-3-8B-Instruct-2512-BF16",  "ministral3_8b_inst",  32, False, False),
    ("mistralai/Ministral-3-14B-Base-2512",          "ministral3_14b_base", 16, False, True),
    ("mistralai/Ministral-3-14B-Instruct-2512-BF16", "ministral3_14b_inst", 16, False, False),
]

HF_TOKEN = os.environ.get("HF_TOKEN") or None
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get("HF_TOKEN") or None
    except Exception:
        HF_TOKEN = None

# ---------- constants ----------
CANONICAL_LABELS = [
    unicodedata.normalize("NFC", x)
    for x in ["[i]", "[ɪ]", "[e]", "[ḭː]", "[iː]", "[palatal_marker]", "[j]", "[æ]", "other"]
]
OPTION_LETTERS = list("ABCDEFGHI")

DESC_ONLY = {
    "[i]": "short close front unrounded vowel",
    "[ɪ]": "short near-close front vowel",
    "[e]": "short close-mid front vowel",
    "[ḭː]": "long close front vowel with stød",
    "[iː]": "long close front vowel without stød",
    "[palatal_marker]": "orthographic i marking palatalization, not an independent vowel",
    "[j]": "palatal approximant glide",
    "[æ]": "open-mid/near-open front vowel",
    "other": "any other realization (silent, diphthong [aɪ], [ɛ], etc.)",
}

VERIFIED_EXAMPLES = {
    "[i]": ["suffiks", "snit"],
    "[ɪ]": ["essig", "numerisk"],
    "[e]": ["vinkel", "blink"],
    "[ḭː]": ["energi", "video"],
    "[iː]": ["vibe", "fire"],
    "[palatal_marker]": ["funktion", "torsion"],
    "[j]": ["periode", "stadium"],
    "[æ]": ["drikke", "strimmel"],
    "other": [],
}
EXCLUDED_WORDS = {w.casefold() for ws in VERIFIED_EXAMPLES.values() for w in ws}

DANISH_PHONETIC_RULES = """
Key Danish phonological tendencies for the target letter i:
1. Vowel length: When the target letter i is followed by two or more consonants, it is almost always a short vowel ([i], [ɪ], [e], or [æ]). When followed by zero or one consonant, it can be a long vowel ([iː] or [ḭː] with stød) or a short vowel ([i]).
2. Word-final suffixes: In word-final -ig, -isk, -ing, and -ering endings, the target letter i is overwhelmingly realized as [ɪ].
3. r-coloring: When adjacent to the letter r, the target letter i can lower to [æ] (especially in stressed syllables), though [i], [ɪ], [iː], and [ḭː] remain more common overall.
4. Palatalization and glides: In -tion and -sion endings, the target letter i is almost always [palatal_marker]. Before other vowels (e.g., -ie, -ia, -ium), it is frequently a glide [j], an independent vowel ([i] or [ɪ]), or [palatal_marker].
""".strip()


# ---------- helpers ----------
def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mark_target_i(word, idx):
    idx = int(idx)
    return f"{word[:idx]}<{word[idx]}>{word[idx+1:]}"


def map_gold_canonical(label):
    s = unicodedata.normalize("NFC", str(label)).strip()
    return s if s in CANONICAL_LABELS[:-1] else "other"


def make_context(row):
    left = str(row["left_letter"]) if pd.notna(row["left_letter"]) else "#"
    vowels = set("aeiouyæøåAEIOUYÆØÅ")
    if left == "#":
        l_cls = "#"
    elif left in vowels:
        l_cls = "V"
    elif left.isalpha():
        l_cls = "C"
    else:
        l_cls = "S"
    word = str(row["word"])
    idx = int(row["i_index"])
    return f"{l_cls}@{word[idx + 1 : idx + 4]}"


def compute_context_major(target_df, train_df, min_types=5):
    ref_types = train_df.drop_duplicates(subset=["word", "i_index", "gold_canonical"])
    ctx_counts = ref_types.groupby(["context", "gold_canonical"]).size().unstack(fill_value=0)
    major_map = {}
    for ctx, counts in ctx_counts.iterrows():
        if counts.sum() >= min_types:
            top2 = counts.nlargest(2)
            if len(top2) == 1 or top2.iloc[0] > top2.iloc[1]:
                major_map[ctx] = top2.index[0]
    return target_df["context"].map(major_map)


def build_system_prompt(ordered_labels, use_examples, use_rules=False):
    lines = [
        "You are a Danish phonetics expert.",
        "Predict the narrow IPA realization of the target orthographic letter i (marked with angle brackets, e.g. tr<i>sk) in a Danish word.",
    ]
    if use_rules:
        lines.append("\n" + DANISH_PHONETIC_RULES)
    lines.append("\nChoose exactly ONE option letter:")
    for letter, lbl in zip(OPTION_LETTERS, ordered_labels):
        desc = DESC_ONLY[lbl]
        if use_examples and VERIFIED_EXAMPLES[lbl]:
            lines.append(f"{letter}: {lbl} ({desc}; e.g. {', '.join(VERIFIED_EXAMPLES[lbl])})")
        else:
            lines.append(f"{letter}: {lbl} ({desc})")
    lines.append("\nRespond with ONLY the single option letter (A-I).")
    return "\n".join(lines)


def sample_demos(train_df, target_row, condition, k, rng):
    pool = train_df[train_df["word_lower"] != target_row["word_lower"]]
    if condition == "random_kshot":
        return pool.sample(n=min(k, len(pool)), random_state=rng.randint(0, 10**6)), False, ""
    ctx_pool = pool[pool["context"] == target_row["context"]]
    if condition == "context_kshot":
        if len(ctx_pool) < k:
            return pool.sample(n=min(k, len(pool)), random_state=rng.randint(0, 10**6)), True, "insufficient_context_pool"
        return ctx_pool.sample(n=k, random_state=rng.randint(0, 10**6)), False, ""
    if condition == "balanced_kshot":
        maj = target_row["context_major"]
        if pd.isna(maj):
            if len(ctx_pool) >= k:
                return ctx_pool.sample(n=k, random_state=rng.randint(0, 10**6)), True, "no_context_major_fallback_context"
            return pool.sample(n=min(k, len(pool)), random_state=rng.randint(0, 10**6)), True, "no_context_major_fallback_random"
        if len(ctx_pool) < k:
            return pool.sample(n=min(k, len(pool)), random_state=rng.randint(0, 10**6)), True, "insufficient_context_pool"
        maj_df = ctx_pool[ctx_pool["gold_canonical"] == maj]
        min_df = ctx_pool[ctx_pool["gold_canonical"] != maj]
        n_min = min(len(min_df), k // 2)
        n_maj = min(len(maj_df), k - n_min)
        fell_back = (n_min < k // 2) or (n_maj + n_min < k)
        reason = "insufficient_minor_in_context" if fell_back else ""
        parts = []
        if n_maj > 0:
            parts.append(maj_df.sample(n=n_maj, random_state=rng.randint(0, 10**6)))
        if n_min > 0:
            parts.append(min_df.sample(n=n_min, random_state=rng.randint(0, 10**6)))
        demos = pd.concat(parts).sample(frac=1, random_state=rng.randint(0, 10**6))
        return demos, fell_back, reason
    return pd.DataFrame(), False, ""


def format_messages(messages, tokenizer, is_chat):
    if is_chat:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = messages[0]["content"] + "\n\n"
    for m in messages[1:]:
        if m["role"] == "user":
            text += m["content"]
        else:
            text += f" {m['content']}\n\n"
    return text


def build_prompt(row, condition, train_pool, tokenizer, is_chat):
    use_rules = condition.endswith("_rules")
    base = condition[:-6] if use_rules else condition
    shuffle_rng = random.Random(f"opt_{row['row_id']}_{SEED}")
    demo_rng = random.Random(f"demo_{row['row_id']}_{SEED}")

    ordered = CANONICAL_LABELS.copy()
    if SHUFFLE_OPTIONS:
        shuffle_rng.shuffle(ordered)
    label_to_letter = {lbl: ltr for ltr, lbl in zip(OPTION_LETTERS, ordered)}
    letter_to_label = {ltr: lbl for ltr, lbl in zip(OPTION_LETTERS, ordered)}

    sys_prompt = build_system_prompt(ordered, use_examples=(base == "desc_with_examples"), use_rules=use_rules)
    messages = [{"role": "system", "content": sys_prompt}]

    fell_back, reason = False, ""
    if base.endswith("_kshot"):
        demos, fell_back, reason = sample_demos(train_pool, row, base, K_SHOT, demo_rng)
        for _, d in demos.iterrows():
            messages.append({"role": "user", "content": f"Word: {mark_target_i(d['word'], d['i_index'])}\nOption:"})
            messages.append({"role": "assistant", "content": label_to_letter[d["gold_canonical"]]})

    marked = mark_target_i(row["word"], row["i_index"])
    messages.append({"role": "user", "content": f"Word: {marked}\nOption:"})
    return format_messages(messages, tokenizer, is_chat), marked, letter_to_label, fell_back, reason


def last_token_logits(prompts, model, tokenizer, is_chat):
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=not is_chat).to(model.device)
    pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            position_ids=pos,
            logits_to_keep=1,
        )
    return out.logits[:, -1, :].float()


def summarize(res_df, model_tag, fold_idx, condition):
    eval_res = res_df[~res_df["is_prompt_example"]]
    elig = eval_res[eval_res["context_major"].notna()]
    major_df, minor_df = elig[~elig["is_minor"]], elig[elig["is_minor"]]
    maj_err_n = int((major_df["correct"] == 0).sum())
    min_err_n = int((minor_df["correct"] == 0).sum())
    maj_lo, maj_hi = wilson_ci(maj_err_n, len(major_df))
    min_lo, min_hi = wilson_ci(min_err_n, len(minor_df))
    minor_errs = minor_df[minor_df["correct"] == 0]
    tm_n = int((minor_errs["pred_label"] == minor_errs["context_major"]).sum())
    tm_rate = tm_n / len(minor_errs) if len(minor_errs) else np.nan
    tm_lo, tm_hi = wilson_ci(tm_n, len(minor_errs))

    print(f"\n================ {model_tag} ({PRECISION}) Fold {fold_idx} Summary ({condition}) ================")
    print(f"Total eval targets:    {len(eval_res)} (eligible={len(elig)})")
    print(f"Mean option_mass:      {eval_res['option_mass'].mean():.3f}")
    print(f"Demo fallback rate:    {eval_res['demo_fallback'].mean():.3f}")
    print(f"Overall Accuracy:      {eval_res['correct'].mean():.3f}")
    print(f"Macro F1:              {f1_score(eval_res['gold_label'], eval_res['pred_label'], average='macro', zero_division=0):.3f}")
    print(f"Weighted F1:           {f1_score(eval_res['gold_label'], eval_res['pred_label'], average='weighted', zero_division=0):.3f}")
    if len(major_df):
        print(f"Major error rate:      {maj_err_n/len(major_df):.3f} [{maj_lo:.3f}, {maj_hi:.3f}] (n={len(major_df)})")
    if len(minor_df):
        print(f"Minor error rate:      {min_err_n/len(minor_df):.3f} [{min_lo:.3f}, {min_hi:.3f}] (n={len(minor_df)})")
    print(f"Minor->Major share:    {tm_rate:.3f} [{tm_lo:.3f}, {tm_hi:.3f}] (n_err={len(minor_errs)}, chance=0.125)")
    print(f"Mean p_major (major):  {major_df['p_major'].mean():.3f}")
    print(f"Mean p_major (minor):  {minor_df['p_major'].mean():.3f}")


def run_condition(model, tokenizer, is_chat, opt_ids_t, model_tag, batch_size, fold_idx, train_pool, eval_pool, condition):
    use_rules = condition.endswith("_rules")
    base = condition[:-6] if use_rules else condition
    out_path = os.path.join(OUT_DIR, f"{model_tag}_{PRECISION}_fold{fold_idx}_{condition}.csv")

    ev = eval_pool.copy()
    prompt_words = EXCLUDED_WORDS if base == "desc_with_examples" else set()
    ev["is_prompt_example"] = ev["word_lower"].isin(prompt_words)

    records, done_ids = [], set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        records = prev.to_dict("records")
        done_ids = set(prev["row_id"].tolist())
        if len(done_ids) >= len(ev):
            print(f"[SKIP] {out_path} already complete ({len(done_ids)}/{len(ev)} rows).")
            return
        print(f"Resuming {out_path}: {len(done_ids)}/{len(ev)} already done.")

    todo = ev[~ev["row_id"].isin(done_ids)].reset_index(drop=True)

    if len(todo) > 0:
        start = time.time()
        # longest prompts first: less padding, and an out-of-memory error shows up in the first batch
        items = []
        for _, row in todo.iterrows():
            prompt, marked, letter_to_label, fell_back, reason = build_prompt(row, condition, train_pool, tokenizer, is_chat)
            items.append((len(prompt), prompt, row, marked, letter_to_label, fell_back, reason))
        items.sort(key=lambda x: x[0], reverse=True)

        n_batches = math.ceil(len(items) / batch_size)
        for b in tqdm(range(n_batches), desc=f"{model_tag} fold{fold_idx} {condition}"):
            chunk = items[b * batch_size : (b + 1) * batch_size]
            prompts = [x[1] for x in chunk]

            logits = last_token_logits(prompts, model, tokenizer, is_chat)
            full_probs = torch.softmax(logits, dim=-1)
            opt_probs = torch.softmax(logits[:, opt_ids_t], dim=-1).cpu().numpy()
            opt_mass = full_probs[:, opt_ids_t].sum(dim=-1).cpu().numpy()

            for i, (_, _, row, marked, letter_to_label, fell_back, reason) in enumerate(chunk):
                probs_np = opt_probs[i]
                pred_idx = int(np.argmax(probs_np))
                pred_letter = OPTION_LETTERS[pred_idx]
                pred_label = letter_to_label[pred_letter]
                rec = {
                    "row_id": int(row["row_id"]),
                    "fold": fold_idx,
                    "model": model_tag,
                    "precision": PRECISION,
                    "word": row["word"],
                    "i_index": int(row["i_index"]),
                    "marked_word": marked,
                    "context": row["context"],
                    "context_major": row["context_major"],
                    "is_minor": bool(row["is_minor"]),
                    "is_prompt_example": bool(row["is_prompt_example"]),
                    "gold_label": row["gold_canonical"],
                    "pred_letter": pred_letter,
                    "pred_label": pred_label,
                    "correct": int(pred_label == row["gold_canonical"]),
                    "confidence": float(probs_np[pred_idx]),
                    "option_mass": float(opt_mass[i]),
                    "demo_fallback": fell_back,
                    "demo_fallback_reason": reason,
                }
                for ltr, p in zip(OPTION_LETTERS, probs_np):
                    rec[f"prob_{letter_to_label[ltr]}"] = float(p)
                records.append(rec)

            if (b + 1) % SAVE_EVERY_BATCHES == 0:
                pd.DataFrame(records).to_csv(out_path, index=False)

        elapsed = time.time() - start
        print(f"Finished {len(todo)} new rows in {elapsed/60:.1f} min ({elapsed/len(todo):.3f} s/row)")

    res_df = pd.DataFrame(records).sort_values("row_id").reset_index(drop=True)
    res_df["p_major"] = res_df.apply(
        lambda r: r[f"prob_{r['context_major']}"] if pd.notna(r["context_major"]) else np.nan, axis=1
    )
    res_df.to_csv(out_path, index=False)
    print(f"Saved to: {out_path}  ({len(res_df)}/{len(ev)} rows)")
    summarize(res_df, model_tag, fold_idx, condition)


ALL_CONDITIONS = ["context_kshot", "context_kshot_rules", "balanced_kshot", "desc_only",
                  "random_kshot", "desc_with_examples", "desc_only_rules", "balanced_kshot_rules"]


def parse_args():
    global DATA_PATH, CNN_FOLD_PATH, OUT_DIR, FOLDS_TO_RUN, CONDITIONS_TO_RUN, MODELS_TO_RUN
    tags = [m[1] for m in MODELS_TO_RUN]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="final_labeled_dataset.csv")
    ap.add_argument("--cnn-folds", required=True,
                    help="CNN out-of-fold predictions (03_all_predictions_with_consistency.csv); "
                         "only its word -> fold assignment is used")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS_TO_RUN, choices=ALL_CONDITIONS)
    ap.add_argument("--models", nargs="+", default=tags, choices=tags, help="model tags to run")
    ap.add_argument("--folds", nargs="+", type=int, default=FOLDS_TO_RUN, choices=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    DATA_PATH, CNN_FOLD_PATH, OUT_DIR = a.data, a.cnn_folds, a.out_dir
    FOLDS_TO_RUN, CONDITIONS_TO_RUN = a.folds, a.conditions
    MODELS_TO_RUN = [m for m in MODELS_TO_RUN if m[1] in a.models]
    os.makedirs(OUT_DIR, exist_ok=True)


def main():
    parse_args()
    assert torch.cuda.is_available(), "No GPU found (the thesis runs used a Colab A100)."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB)")
    print(f"Output directory: {OUT_DIR}")

    # 1. data
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["word", "i_index", "gold_label"]).copy()
    df["row_id"] = df.index
    df["word"] = df["word"].astype(str)
    df["gold_label"] = df["gold_label"].astype(str)
    df["group_word"] = df["word"].str.casefold()
    df["word_lower"] = df["group_word"]

    assert all(w[int(i)].lower() == "i" for w, i in zip(df["word"], df["i_index"])), "i_index mismatch!"
    df["gold_canonical"] = df["gold_label"].map(map_gold_canonical)
    other_ratio = (df["gold_canonical"] == "other").mean()
    assert other_ratio < 0.02, f"unexpected gold_label format (other_ratio={other_ratio:.4f})"
    df["context"] = df.apply(make_context, axis=1)

    # 2. word -> fold mapping taken from the CNN baseline file, so every word is in the same fold
    assert os.path.exists(CNN_FOLD_PATH), f"CNN fold file not found: {CNN_FOLD_PATH}"
    cnn_folds = pd.read_csv(CNN_FOLD_PATH, usecols=["word", "fold"], low_memory=False)
    cnn_folds["group_word"] = cnn_folds["word"].astype(str).str.casefold()
    cnn_folds["fold"] = cnn_folds["fold"].astype(int)

    n_per_word = cnn_folds.groupby("group_word")["fold"].nunique()
    assert (n_per_word == 1).all(), "a word is assigned to more than one fold in the CNN file"
    word_to_fold = cnn_folds.drop_duplicates("group_word").set_index("group_word")["fold"].to_dict()

    df["fold"] = df["group_word"].map(word_to_fold)
    missing_rows = int(df["fold"].isna().sum())
    assert missing_rows == 0, f"{missing_rows} rows have no fold in the CNN file"
    df["fold"] = df["fold"].astype(int)
    print(f"Aligned 100% of {len(df)} rows ({df['group_word'].nunique()} unique words) to CNN folds.")

    fold_data = {}
    for f in FOLDS_TO_RUN:
        tr_df = df[df["fold"] != f].copy()
        ev_df = df[df["fold"] == f].copy()
        ev_df["context_major"] = compute_context_major(ev_df, train_df=tr_df, min_types=5)
        ev_df["is_minor"] = ev_df["context_major"].notna() & (ev_df["gold_canonical"] != ev_df["context_major"])
        fold_data[f] = (tr_df, ev_df)
        print(f"Prepared CNN-Aligned Fold {f} | Train: {len(tr_df)} | Eval: {len(ev_df)} ({ev_df['group_word'].nunique()} words)")

    # 3. load and evaluate the models one by one
    for model_id, model_tag, batch_size, disable_think, force_plain in MODELS_TO_RUN:
        eff_bs = batch_size
        if vram_gb < 60 and "14b" in model_tag.lower() and eff_bs > 8:
            eff_bs = 8
            print(f"[VRAM={vram_gb:.1f}GB] Capping batch_size for {model_tag}: {batch_size} -> {eff_bs}")

        print(f"\n==================== Loading {model_id} ====================")
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=HF_TOKEN, fix_mistral_regex=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        is_chat = bool(getattr(tokenizer, "chat_template", None)) and not force_plain

        if disable_think and is_chat:
            orig_apply = tokenizer.apply_chat_template

            def _no_think_apply(*args, **kwargs):
                kwargs.setdefault("enable_thinking", False)
                out = orig_apply(*args, **kwargs)
                if isinstance(out, str) and out.rstrip().endswith("<think>"):
                    out = out.rstrip() + "\n\n</think>\n\n"
                return out

            tokenizer.apply_chat_template = _no_think_apply

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            token=HF_TOKEN,
        )
        model.eval()

        ctx = "" if is_chat else "Option: "
        option_token_ids = [tokenizer.encode(ctx + l, add_special_tokens=False)[-1] for l in OPTION_LETTERS]
        assert len(set(option_token_ids)) == len(OPTION_LETTERS), "option letters map to the same token"
        opt_ids_t = torch.tensor(option_token_ids, device=model.device)
        print(f"Loaded {model_id} | IS_CHAT={is_chat} | force_plain={force_plain} | batch_size={eff_bs} | Option tokens: {[tokenizer.decode(t) for t in option_token_ids]}")

        # sanity check before the run: probability mass on the option letters
        tr0, ev0 = fold_data[FOLDS_TO_RUN[0]]
        p0, *_ = build_prompt(ev0.iloc[0], "context_kshot", tr0, tokenizer, is_chat)
        probs0 = torch.softmax(last_token_logits([p0], model, tokenizer, is_chat)[0], dim=-1)
        top0 = probs0.topk(10)
        print("Prompt tail:", repr(p0[-150:]))
        print("Top-10:", [(tokenizer.decode(t), round(v, 3)) for v, t in zip(top0.values.tolist(), top0.indices.tolist())])
        mass0 = probs0[opt_ids_t].sum().item()
        print(f"Sanity check option_mass = {mass0:.3f}")
        if mass0 < 0.1:
            print(f"[WARNING] {model_tag} option_mass too low ({mass0:.3f}), skipping this model!")
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            continue

        for fold_idx in FOLDS_TO_RUN:
            train_pool, eval_pool = fold_data[fold_idx]
            for cond in CONDITIONS_TO_RUN:
                run_condition(
                    model, tokenizer, is_chat, opt_ids_t,
                    model_tag, eff_bs, fold_idx, train_pool, eval_pool, cond
                )

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    print("\nAll models completed!")


if __name__ == "__main__":
    main()
