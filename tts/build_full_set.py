"""
build_full_set.py - every word in final_labeled_dataset.csv -> TTS input + one scoring target per <i>.

Outputs
  full_tts_input.csv   item_id, word (original spelling and case)     -> generate_tts.py --input
  full_targets.csv     one row per <i> occurrence (and per IPA variant of homographs)
                       -> pr_score.py --words

Each <i> occurrence gets
  target_token  index of its vowel in the IPA token list (found by vowel order), so the scorer
                can locate stressed AND unstressed targets and several <i> in one word
  scorable      False when the <i> is not an independent vowel ([j], palatal marker, silent,
                unresolved) or its vowel cannot be located (letter and IPA vowel counts differ
                and the gold vowel is not unique in the IPA); such words still get a
                whole-word phone error rate, only the target-vowel check is skipped
  stress        stressed / unstressed / unclear
  is_proper     proper noun (pos 'prop')
  multiword     contains a space or hyphen
  variant       0,1,.. for homographs with several dictionary pronunciations (scorer keeps the best)

Usage:
  python build_full_set.py --lexicon data/lexicon/final_labeled_dataset.csv --out full_set
"""
import argparse, os, re

import pandas as pd


def target_token_and_stress(r):
    """(token index of this <i>'s vowel in the IPA token list, stress) or (None, reason)."""
    toks = [t for t in str(r.ipa).strip("/").strip("_").split("_") if t]
    if r.phonetic_role != "independent_vowel":
        return None, "not_a_vowel"
    vs = [v.strip("[]") for v in str(r.ipa_vowels).split("|")] if isinstance(r.ipa_vowels, str) else []
    pos, j = [], 0
    for k, t in enumerate(toks):
        if j < len(vs) and t == vs[j]:
            pos.append(k)
            j += 1
    if j == len(vs) and r.written_vowel_count == r.ipa_vowel_count and r.written_vowel_number <= len(pos):
        t = pos[r.written_vowel_number - 1]                    # letter and IPA vowels line up
    else:
        # counts differ (deleted/merged vowels): accept only if the gold vowel occurs exactly once
        gold = str(r.gold_label).strip("[]")
        hits = [k for k, tok in enumerate(toks) if tok == gold]
        if len(hits) != 1:
            return None, "unaligned"
        t = hits[0]
    if "ˈ" in toks:
        s = toks.index("ˈ")
        first = [p for p in pos if p > s]
        stress = "stressed" if first and first[0] == t else "unstressed"
    else:
        stress = "unclear"
    return t, stress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", default="data/lexicon/final_labeled_dataset.csv")
    ap.add_argument("--out", default="full_set")
    args = ap.parse_args()

    df = pd.read_csv(args.lexicon)
    df["word"] = df.word.astype(str)
    words = sorted(df.word.unique())
    ids = {w: f"w{k:05d}" for k, w in enumerate(words)}
    df["item_id"] = df.word.map(ids)

    res = df.apply(lambda r: pd.Series(target_token_and_stress(r), index=["target_token", "stress"]), axis=1)
    df = pd.concat([df, res], axis=1)
    df["scorable"] = df.target_token.notna()
    df.loc[~df.scorable, "stress"] = df.loc[~df.scorable, "stress"].where(
        df.loc[~df.scorable, "stress"].isin(["stressed", "unstressed", "unclear"]), "unclear")
    df["is_proper"] = df.pos.astype(str).str.startswith("prop")
    df["multiword"] = df.word.str.contains(r"[\s\-]")
    df = df.drop_duplicates(["word", "i_occurrence", "ipa"])          # same entry listed twice
    df["variant"] = df.groupby(["word", "i_occurrence"]).cumcount()
    df["homograph"] = df.groupby("word").ipa.transform("nunique") > 1

    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame({"item_id": [ids[w] for w in words], "word": words}).to_csv(
        os.path.join(args.out, "full_tts_input.csv"), index=False)
    targets = df.rename(columns={"i_occurrence": "occ", "right_bigram": "context"})[
        ["item_id", "word", "occ", "variant", "ipa", "target_token", "gold_label", "phonetic_role",
         "stress", "scorable", "is_proper", "multiword", "homograph", "context", "source_id"]]
    targets["target_token"] = targets.target_token.astype("Int64")
    targets.to_csv(os.path.join(args.out, "full_targets.csv"), index=False)

    print(f"{len(words)} words for TTS, {len(targets)} <i> targets "
          f"({targets.scorable.sum()} scorable for the target vowel)")
    print("scorable targets by stress:", targets[targets.scorable].stress.value_counts().to_dict())
    print("proper nouns:", targets.drop_duplicates("item_id").is_proper.sum(), "words")
    print("not scorable, by role:", targets[~targets.scorable].phonetic_role.value_counts().to_dict())


if __name__ == "__main__":
    main()
