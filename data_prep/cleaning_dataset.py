
# Part 1: Cleaning Dataset

# vowel-word alignment

from __future__ import annotations

import csv
import sys
import unicodedata
from pathlib import Path


# %% [markdown]
# written_vowels:
# 
# Danish orthographic vowel letters, plus a few common foreign vowels that can affect vowel-order alignment before/after the target written "i".
# 
# IPA_vowels:
# 
# IPA vowel symbols likely to occur in Danish pronunciation transcriptions.
# In the original source csv, ɤ is used for Danish soft d-like material, so it is not
# counted as a vowel nucleus for written-vowel alignment.
# 
# IPA_POST_VOWEL_MARKS: Marks that should attach to a vowel realization if they follow it.
# 
# 

# %%
WRITTEN_VOWELS = set("aeiouyæøåéèáàóòúùíìäöü")
IPA_VOWELS = set("ɒ ɑ a ɐ e ə i ɪ o u ʊ y ɛ ɶ æ œ ø ʌ ɔ".split())
I_LIKE_VOWELS = {"i", "ɪ"}
IPA_POST_VOWEL_MARKS = set("ːˑˀ̃")

# %%
with open("IPA_words_with_letter_i.csv", "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f, delimiter=";")
    
    for row in reader:
        source_id = row["ID"]
        word      = row["ORTH"]
        ipa       = row["IPA"]
        pos       = row["POS"]

# %% [markdown]
# strip_ipa_wrappers: Remove broad wrappers while preserving IPA symbols and separators.
# 
# clean_ipa_for_char_scan: Remove separators and stress marks for character-level IPA scanning.
# 
# ips_unit_tokens:Return IPA units from Ruben's underscore-separated notation.
# 
# Example: /_ˈ_s_n_i_t_/ -> ["s", "n", "i", "t"]
# 
# token_base_char: Return the base IPA character of a token.
# 
# This handles tokens such as "ḛː" and "̰ɐ" by ignoring combining marks until it finds the actual segment character.
# 
# 

# %%
def strip_ipa_wrappers(ipa: str) -> str:
    
    ipa = ipa.strip()
    ipa = ipa.replace("[", "").replace("]", "")
    ipa = ipa.replace("/", "")
    ipa = ipa.replace(" ", "")
    return ipa


def clean_ipa_for_char_scan(ipa: str) -> str:
    
    ipa = strip_ipa_wrappers(ipa)
    ipa = ipa.replace("_", "")
    ipa = ipa.replace("ˈ", "").replace("ˌ", "")
    ipa = ipa.replace(".", "")
    return ipa


def ipa_unit_tokens(ipa: str) -> list[str]:

    ipa = strip_ipa_wrappers(ipa)
    if "_" not in ipa:
        return []

    tokens = []
    for token in ipa.split("_"):
        token = token.strip().replace("ˈ", "").replace("ˌ", "").replace(".", "")
        if token:
            tokens.append(token)
    return tokens


def token_base_char(token: str) -> str:
    
    for char in unicodedata.normalize("NFD", token):
        if unicodedata.combining(char) == 0 and char not in IPA_POST_VOWEL_MARKS:
            return char
    return ""


def token_vowel_nucleus(token: str) -> str | None:
    """Return the token if it is vowel-like, otherwise None."""
    if token_base_char(token) in IPA_VOWELS:
        return token
    return None


def is_i_like_nucleus(nucleus: str) -> bool:
    """Return True for IPA nuclei that can directly realize written i."""
    return token_base_char(nucleus) in I_LIKE_VOWELS


def nearby_i_like_nucleus(ipa_nuclei: list[str], vowel_number: int) -> str | None:
    """Find an i-like IPA nucleus near the simple vowel-order position."""
    for offset in (0, 1, -1):
        index = vowel_number + offset
        if 0 <= index < len(ipa_nuclei) and is_i_like_nucleus(ipa_nuclei[index]):
            return ipa_nuclei[index]
    return None

# %%
def written_vowel_positions(word: str) -> list[int]:
    """Return positions of written vowel letters in the word."""
    return [
        index
        for index, char in enumerate(word.lower())
        if char in WRITTEN_VOWELS
    ]


def written_i_positions(word: str) -> list[int]:
    """Return positions of written i/I in the word."""
    return [
        index
        for index, char in enumerate(word.lower())
        if char == "i"
    ]


def boundary_char(word: str, index: int) -> str:
    """Return the character at index, or # if index is outside the word."""
    if index < 0 or index >= len(word):
        return "#"
    return word[index]

# %%
def left_bigram(word: str, index: int) -> str:
    """Return up to two letters before index, using # for word boundary."""
    value = word[max(0, index - 2):index]
    return ("#" * (2 - len(value))) + value


def right_bigram(word: str, index: int) -> str:
    """Return up to two letters after index, using # for word boundary."""
    value = word[index + 1:index + 3]
    return value + ("#" * (2 - len(value)))


def word_position(word: str, index: int) -> str:
    """Classify the position of the written i in the word."""
    if index == 0:
        return "initial"
    if index == len(word) - 1:
        return "final"
    return "medial"


def is_consonant(char: str) -> bool:
    """Return True if char is a written consonant letter."""
    return char.isalpha() and char.lower() not in WRITTEN_VOWELS


def nearest_consonant(word: str, index: int, direction: int) -> str:
    """Find the nearest consonant to the left or right of index."""
    j = index + direction
    while 0 <= j < len(word):
        char = word[j].lower()
        if is_consonant(char):
            return char
        j += direction
    return "#"

# %% [markdown]
# Return True when a later written e is likely responsible for a vowel-count mismatch.
# 
# Examples include endings such as -e, -el, -en, -er, and -et where the written e may have no independent vowel nucleus in raw data's IPA notation.
# 
# This is intentionally conservative: it only helps target i when the possibly silent written e is after the target i.
# 

# %%
def has_likely_silent_final_e_after_target(word: str, target_index: int) -> bool:
   
    lower_word = word.lower()
    for ending in ("e", "el", "en", "er", "et"):
        if not lower_word.endswith(ending):
            continue
        ending_start = len(lower_word) - len(ending)
        e_index = lower_word.find("e", ending_start)
        if e_index > target_index:
            return True
    return False

# %% [markdown]
# 
# Return IPA vowel indices whose nucleus is immediately preceded by a symbol.
# 
# This lets us connect a written i before another written vowel to IPA patterns such as j_æ or ɕ_o without treating every j/ɕ in the word as relevant to the target i.
# 

# %%
def next_char_is_written_vowel(word: str, index: int) -> bool:
    """Return True when the target letter is immediately followed by a vowel."""
    next_index = index + 1
    return next_index < len(word) and word[next_index].lower() in WRITTEN_VOWELS


def previous_char_is_written_vowel(word: str, index: int) -> bool:
    """Return True when the target letter is immediately preceded by a vowel."""
    previous_index = index - 1
    return previous_index >= 0 and word[previous_index].lower() in WRITTEN_VOWELS


def ipa_vowel_indices_after_symbol(ipa: str, symbols: set[str]) -> set[int]:
    
    tokens = ipa_unit_tokens(ipa)
    if not tokens:
        return set()

    indices: set[int] = set()
    vowel_index = 0
    prev_token_was_vowel = False
    prev_token_matched_symbol = False

    for token in tokens:
        nucleus = token_vowel_nucleus(token)
        if nucleus is None:
            prev_token_was_vowel = False
            prev_token_matched_symbol = any(symbol in token for symbol in symbols)
            continue

        base = token_base_char(nucleus)
        is_phantom_r_vowel = base == "ɐ" and prev_token_was_vowel
        if not is_phantom_r_vowel:
            if prev_token_matched_symbol:
                indices.add(vowel_index)
            vowel_index += 1

        prev_token_was_vowel = True
        prev_token_matched_symbol = False

    return indices


def is_following_vowel_mark(char: str) -> bool:
    """Return True for marks that attach to a preceding vowel."""
    return char in IPA_POST_VOWEL_MARKS or unicodedata.combining(char) != 0

def nuclei_from_string(value: str) -> list[str]:
    """Extract IPA vowel nuclei from a token or cleaned IPA string."""
    nuclei: list[str] = []
    i = 0

    while i < len(value):
        char = value[i]

        if char in IPA_VOWELS:
            nucleus = char
            j = i + 1

            while j < len(value) and is_following_vowel_mark(value[j]):
                nucleus += value[j]
                j += 1

            nuclei.append(nucleus)
            i = j
        else:
            i += 1

    return nuclei

# %% [markdown]
#  Extract IPA vowel nuclei.
# 
# A nucleus is a vowel symbol plus following length/stød/diacritic marks, for example "e", "iː", "eˀ", "iːˀ".
# 
# Raw data's dictionary separates IPA units with underscores. In this notation, a token like "ɐ" or "̰ɐ" immediately following another vowel often reflects r-vocalisation rather than an independent written vowel. We ignore those "phantom ɐ" tokens for automatic vowel-order alignment, but keep them in a separate column for manual review.

# %%
def ipa_vowel_nuclei(ipa: str) -> list[str]:
    return ipa_vowel_nuclei_with_ignored(ipa)[0]


def ipa_vowel_nuclei_with_ignored(ipa: str) -> tuple[list[str], list[str]]:
   
    tokens = ipa_unit_tokens(ipa)
    if tokens:
        nuclei: list[str] = []
        ignored: list[str] = []
        prev_token_was_vowel = False

        for token in tokens:
            nucleus = token_vowel_nucleus(token)
            if nucleus is None:
                prev_token_was_vowel = False
                continue

            base = token_base_char(nucleus)
            is_phantom_r_vowel = base == "ɐ" and prev_token_was_vowel
            if is_phantom_r_vowel:
                ignored.append(nucleus)
            else:
                nuclei.append(nucleus)

            prev_token_was_vowel = True

        return nuclei, ignored

    return nuclei_from_string(clean_ipa_for_char_scan(ipa)), []


# %%
def has_ignored_vocalized_consonant_offglide(ignored_nuclei):
    return any(token_base_char(nucleus) == "ʊ" for nucleus in ignored_nuclei)


def ipa_i_like_nuclei_before_vocalized_offglide(ipa):
    tokens = ipa_unit_tokens(ipa)
    if not tokens:
        return []

    nuclei = []
    prev_token_was_vowel = False
    prev_kept_nucleus = ""

    for token in tokens:
        nucleus = token_vowel_nucleus(token)
        if nucleus is None:
            prev_token_was_vowel = False
            continue

        base = token_base_char(nucleus)
        is_phantom_r_vowel = base == "ɐ" and prev_token_was_vowel
        is_vocalized_consonant_offglide = (
            base == "ʊ"
            and prev_token_was_vowel
            and prev_kept_nucleus
            and is_i_like_nucleus(prev_kept_nucleus)
        )

        if is_vocalized_consonant_offglide:
            nuclei.append(prev_kept_nucleus)
        elif not is_phantom_r_vowel:
            prev_kept_nucleus = nucleus

        prev_token_was_vowel = True

    return nuclei


def ipa_vowel_nuclei_with_ignored(ipa):
    tokens = ipa_unit_tokens(ipa)
    if tokens:
        nuclei = []
        ignored = []
        prev_token_was_vowel = False
        prev_kept_nucleus = ""

        for token in tokens:
            nucleus = token_vowel_nucleus(token)
            if nucleus is None:
                prev_token_was_vowel = False
                continue

            base = token_base_char(nucleus)
            is_phantom_r_vowel = base == "ɐ" and prev_token_was_vowel
            is_vocalized_consonant_offglide = (
                base == "ʊ"
                and prev_token_was_vowel
                and prev_kept_nucleus
                and is_i_like_nucleus(prev_kept_nucleus)
            )

            if is_phantom_r_vowel or is_vocalized_consonant_offglide:
                ignored.append(nucleus)
            else:
                nuclei.append(nucleus)
                prev_kept_nucleus = nucleus

            prev_token_was_vowel = True

        return nuclei, ignored

    return nuclei_from_string(clean_ipa_for_char_scan(ipa)), []

# %%
def nonvocalic_i_positions_from_ipa(
    word,
    ipa_vowel_indices_after_glide,
    ipa_vowel_indices_after_palatal,
):
    """
    Find written i positions that are not independent vowels,
    e.g. i = [j] or i = palatal_marker.
    """
    lower_word = word.lower()
    vowel_positions = written_vowel_positions(lower_word)
    positions = set()

    for i_index in written_i_positions(lower_word):
        if not next_char_is_written_vowel(lower_word, i_index):
            continue

        written_vowel_number = vowel_positions.index(i_index)

        if (
            written_vowel_number in ipa_vowel_indices_after_glide
            or written_vowel_number in ipa_vowel_indices_after_palatal
        ):
            positions.add(i_index)

    return positions

# %%
def nonvocalic_i_positions_from_ipa(
    word,
    ipa_vowel_indices_after_glide,
    ipa_vowel_indices_after_palatal,
):
    lower_word = word.lower()
    vowel_positions = written_vowel_positions(lower_word)
    positions = set()

    for i_index in written_i_positions(lower_word):
        if not next_char_is_written_vowel(lower_word, i_index):
            continue

        written_vowel_number = vowel_positions.index(i_index)

        if (
            written_vowel_number in ipa_vowel_indices_after_glide
            or written_vowel_number in ipa_vowel_indices_after_palatal
        ):
            positions.add(i_index)

    return positions


def extract_i_realizations(word: str, ipa: str) -> list[dict[str, str]]:
    lower_word = word.lower()
    vowel_positions = written_vowel_positions(lower_word)

    ipa_nuclei, ignored_phantom_vowels = ipa_vowel_nuclei_with_ignored(ipa)
    ipa_vowel_indices_after_glide = ipa_vowel_indices_after_symbol(ipa, {"j", "ɥ"})
    ipa_vowel_indices_after_palatal = ipa_vowel_indices_after_symbol(ipa, {"ɕ"})
    ipa_i_like_before_vocalized_offglides = ipa_i_like_nuclei_before_vocalized_offglide(ipa)

    nonvocalic_i_positions = nonvocalic_i_positions_from_ipa(
        lower_word,
        ipa_vowel_indices_after_glide,
        ipa_vowel_indices_after_palatal,
    )

    rows = []
    i_positions = written_i_positions(lower_word)

    vocalized_consonant_i_positions = [
        i_index
        for i_index in i_positions
        if boundary_char(lower_word, i_index + 1) in {"v", "b"}
    ]

    for i_occurrence, i_index in enumerate(i_positions, start=1):
        written_vowel_number = vowel_positions.index(i_index)

        if written_vowel_number < len(ipa_nuclei):
            auto_guess = f"[{ipa_nuclei[written_vowel_number]}]"
            status = "auto_vowel_order"
        else:
            auto_guess = ""
            status = "needs_manual_check"

        written_ipa_vowel_delta = len(vowel_positions) - len(ipa_nuclei)

        if written_ipa_vowel_delta != 0:
            later_nonvocalic_i_count = sum(
                1 for position in nonvocalic_i_positions if position > i_index
            )

            likely_silent_final_e_count = int(
                has_likely_silent_final_e_after_target(lower_word, i_index)
            )

            explainable_later_vowel_count = (
                later_nonvocalic_i_count + likely_silent_final_e_count
            )

            if (
                auto_guess
                and written_ipa_vowel_delta == 1
                and has_likely_silent_final_e_after_target(lower_word, i_index)
            ):
                status = "auto_before_likely_silent_final_e"

            elif (
                auto_guess
                and later_nonvocalic_i_count
                and 0 < written_ipa_vowel_delta <= explainable_later_vowel_count
            ):
                status = "auto_before_later_nonvocalic_i"

            else:
                status = "needs_manual_check"

        if (
            status in {
                "needs_manual_check",
                "auto_vowel_order",
                "auto_before_likely_silent_final_e",
                "auto_before_later_nonvocalic_i",
            }
            and next_char_is_written_vowel(lower_word, i_index)
        ):
            if written_vowel_number in ipa_vowel_indices_after_glide:
                auto_guess = "[j]"
                status = "auto_glide_j"
            elif written_vowel_number in ipa_vowel_indices_after_palatal:
                auto_guess = "[palatal_marker]"
                status = "auto_palatal_marker"

        if (
            status == "needs_manual_check"
            and boundary_char(lower_word, i_index + 1) in {"v", "b"}
            and has_ignored_vocalized_consonant_offglide(ignored_phantom_vowels)
        ):
            vocalized_i_number = vocalized_consonant_i_positions.index(i_index)

            if vocalized_i_number < len(ipa_i_like_before_vocalized_offglides):
                i_like_nucleus = ipa_i_like_before_vocalized_offglides[vocalized_i_number]
            else:
                i_like_nucleus = nearby_i_like_nucleus(ipa_nuclei, written_vowel_number)

            if i_like_nucleus:
                auto_guess = f"[{i_like_nucleus}]"
                status = "auto_i_before_vocalized_consonant"

        if (
            status in {
                "auto_vowel_order",
                "auto_before_likely_silent_final_e",
                "needs_manual_check",
            }
            and previous_char_is_written_vowel(lower_word, i_index)
            and boundary_char(lower_word, i_index - 1) != "i"
        ):
            current_nucleus = (
                ipa_nuclei[written_vowel_number]
                if written_vowel_number < len(ipa_nuclei)
                else ""
            )

            i_like_nucleus = None

            if status == "needs_manual_check":
                i_like_nucleus = nearby_i_like_nucleus(ipa_nuclei, written_vowel_number)
            elif current_nucleus and not is_i_like_nucleus(current_nucleus):
                i_like_nucleus = nearby_i_like_nucleus(ipa_nuclei, written_vowel_number)

            if i_like_nucleus:
                auto_guess = f"[{i_like_nucleus}]"
                status = "needs_manual_check_possible_independent_i_after_vowel"

        if (
            status == "needs_manual_check"
            and not auto_guess
            and previous_char_is_written_vowel(lower_word, i_index)
        ):
            previous_vowel_number = written_vowel_number - 1

            if 0 <= previous_vowel_number < len(ipa_nuclei):
                previous_nucleus = ipa_nuclei[previous_vowel_number]
                auto_guess = f"[{previous_nucleus}]"

                if (
                    is_i_like_nucleus(previous_nucleus)
                    and boundary_char(lower_word, i_index - 1) != "i"
                ):
                    status = "needs_manual_check_possible_independent_i_after_vowel"
                else:
                    status = "auto_vowel_sequence"

        if (
            status == "needs_manual_check"
            and previous_char_is_written_vowel(lower_word, i_index)
        ):
            status = "needs_manual_check_possible_vowel_sequence"

        realization = auto_guess if status.startswith("auto_") else ""

        if status in {
            "auto_vowel_order",
            "auto_before_likely_silent_final_e",
            "auto_before_later_nonvocalic_i",
            "auto_i_before_vocalized_consonant",
        }:
            phonetic_role = "independent_vowel"
        elif status == "auto_glide_j":
            phonetic_role = "glide"
        elif status == "auto_palatal_marker":
            phonetic_role = "palatal_marker"
        elif status == "auto_vowel_sequence":
            phonetic_role = "vowel_sequence"
        elif status == "needs_manual_check_possible_vowel_sequence":
            phonetic_role = "possible_vowel_sequence"
        elif status == "needs_manual_check_possible_independent_i_after_vowel":
            phonetic_role = "possible_independent_vowel"
        else:
            phonetic_role = "unresolved"

        rows.append({
            "i_occurrence": str(i_occurrence),
            "i_index": str(i_index),
            "left_letter": boundary_char(lower_word, i_index - 1),
            "right_letter": boundary_char(lower_word, i_index + 1),
            "left_bigram": left_bigram(lower_word, i_index),
            "right_bigram": right_bigram(lower_word, i_index),
            "previous_consonant": nearest_consonant(lower_word, i_index, -1),
            "next_consonant": nearest_consonant(lower_word, i_index, 1),
            "word_position": word_position(lower_word, i_index),
            "written_vowel_number": str(written_vowel_number + 1),
            "written_vowel_count": str(len(vowel_positions)),
            "ipa_vowel_count": str(len(ipa_nuclei)),
            "ipa_vowels": "|".join(f"[{vowel}]" for vowel in ipa_nuclei),
            "ignored_phantom_vowels": "|".join(
                f"[{vowel}]" for vowel in ignored_phantom_vowels
            ),
            "auto_guess": auto_guess,
            "phonetic_realization": realization,
            "phonetic_role": phonetic_role,
            "alignment_status": status,
        })

    return rows

# %%
# Extra rules discovered during manual annotation.
# Paste this cell AFTER the original extract_i_realizations(...)
# and BEFORE build_cleaned_dataset(...).

if "_base_extract_i_realizations" not in globals():
    _base_extract_i_realizations = extract_i_realizations


def ipa_has_i_ng(ipa):
    tokens = ipa_unit_tokens(ipa)
    for a, b in zip(tokens, tokens[1:]):
        if token_base_char(a) == "ɪ" and "ŋ" in b:
            return True
    return False


def ipa_has_ai_diphthong(ipa):
    tokens = ipa_unit_tokens(ipa)
    for a, b in zip(tokens, tokens[1:]):
        if token_base_char(a) == "a" and token_base_char(b) == "ɪ":
            return True
    return False


def last_i_like_nucleus(ipa):
    nuclei = ipa_vowel_nuclei(ipa)
    for nucleus in reversed(nuclei):
        if token_base_char(nucleus) in {"i", "ɪ"}:
            return nucleus
    return None


def extra_manual_pattern_rule(word, ipa, i_index, auto_guess):
    lower_word = word.lower()

    left_char = lower_word[i_index - 1] if i_index > 0 else "#"
    right_char = lower_word[i_index + 1] if i_index + 1 < len(lower_word) else "#"

    # 1. -lig: i = [ɪ], final g is silent
    if (
        lower_word.endswith("lig")
        and lower_word[i_index:i_index + 2] == "ig"
        and last_i_like_nucleus(ipa)
        and token_base_char(last_i_like_nucleus(ipa)) == "ɪ"
    ):
        return "[ɪ]", "independent_vowel", "auto_lig_suffix_i"

    # 2. -ing / -inge: i = [ɪ], ng = [ŋ]
    if (
        (lower_word.endswith("ing") or lower_word.endswith("inge"))
        and lower_word[i_index:i_index + 3] == "ing"
        and ipa_has_i_ng(ipa)
    ):
        return "[ɪ]", "independent_vowel", "auto_ing_suffix_i"

    # 3. word-final i: use the final i-like IPA nucleus
    if i_index == len(lower_word) - 1:
        nucleus = last_i_like_nucleus(ipa)
        if nucleus and token_base_char(nucleus) == "i":
            return f"[{nucleus}]", "independent_vowel", "auto_final_i"

    # 4. ii sequence: written ii corresponds to one i-like vowel
    if left_char == "i" or right_char == "i":
        nucleus = last_i_like_nucleus(ipa)
        if nucleus:
            return f"[{nucleus}]", "vowel_sequence", "auto_ii_sequence"

    # 5. a_ɪ diphthong: written i participates in [aɪ]
    if ipa_has_ai_diphthong(ipa) and auto_guess in {"[a]", "[ɪ]", "[̰ɪ]"}:
        return "[aɪ]", "vowel_sequence", "auto_ai_diphthong_i"

    return None


def extract_i_realizations(word: str, ipa: str) -> list[dict[str, str]]:
    rows = _base_extract_i_realizations(word, ipa)

    for row in rows:
        status = str(row.get("alignment_status", ""))

        if not status.startswith("needs_manual_check"):
            continue

        i_index = int(row["i_index"])
        auto_guess = str(row.get("auto_guess", ""))

        extra_rule = extra_manual_pattern_rule(
            word=word,
            ipa=ipa,
            i_index=i_index,
            auto_guess=auto_guess,
        )

        if not extra_rule:
            continue

        new_label, new_role, new_status = extra_rule

        row["auto_guess"] = new_label
        row["phonetic_realization"] = new_label
        row["phonetic_role"] = new_role
        row["alignment_status"] = new_status

    return rows

# %%
def build_cleaned_dataset(input_csv: Path, output_csv: Path) -> None:
    
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")  
        output_rows = []

        for row_number, row in enumerate(reader, start=1):
            word      = (row.get("ORTH") or "").strip()  
            ipa       = (row.get("IPA")  or "").strip()
            source_id = (row.get("ID")   or "").strip()
            pos       = (row.get("POS")  or "").strip()

            if "i" not in word.lower():
                continue

            for extracted in extract_i_realizations(word, ipa):
                output_rows.append({
                    "source_id":  source_id,
                    "source_row": str(row_number),
                    "word":       word,
                    "ipa":        ipa,
                    "pos":        pos,
                    **extracted,
                })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "source_id", "source_row", "word", "ipa", "pos",
            "i_occurrence", "i_index", "left_letter", "right_letter",
            "left_bigram", "right_bigram", "previous_consonant", "next_consonant",
            "word_position", "written_vowel_number", "written_vowel_count",
            "ipa_vowel_count", "ipa_vowels", "ignored_phantom_vowels",
            "auto_guess", "phonetic_realization", "phonetic_role", "alignment_status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows to {output_csv}")


build_cleaned_dataset(
    Path("IPA_words_with_letter_i.csv"),
    Path("cleaned_dataset_full.csv")
)

# %%
def build_cleaned_dataset(input_csv: Path, output_csv: Path) -> None:
    
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        output_rows = []

        for row_number, row in enumerate(reader, start=1):
            word = (row.get("ORTH") or "").strip()
            ipa  = (row.get("IPA")  or "").strip()

            if "i" not in word.lower():
                continue

            for extracted in extract_i_realizations(word, ipa):
                output_rows.append({
                    "word":                 word,
                    "ipa":                  ipa,
                    "auto_guess":           extracted["auto_guess"],
                    "phonetic_realization": extracted["phonetic_realization"],
                    "alignment_status":     extracted["alignment_status"],
                })

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "word", "ipa", "auto_guess", "phonetic_realization", "alignment_status"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows to {output_csv}")


build_cleaned_dataset(
    Path("IPA_words_with_letter_i.csv"),
    Path("cleaned_dataset_review.csv")
)

# %%
import pandas as pd

df = pd.read_csv("cleaned_dataset_full.csv")

manual_check = df[df["alignment_status"].str.startswith("needs_manual_check")]

manual_check.to_csv("manual_check.csv", index=False)

print(f"需要手动检查的行：{len(manual_check)} / 共 {len(df)} 行")

# %%
print(manual_check["alignment_status"].value_counts())

# %%
import pandas as pd

df = pd.read_csv("cleaned_dataset_full.csv")

normal = ["auto_vowel_order"]

special = df[~df["alignment_status"].isin(normal)]

special.to_csv("special_cases.csv", index=False)

print(f"特殊情况行：{len(special)} / 共 {len(df)} 行")
print()
print(special["alignment_status"].value_counts())

# %%
import pandas as pd

df = pd.read_csv("cleaned_dataset_full.csv")

manual_check = df[df["alignment_status"].str.startswith("needs_manual_check")].copy()

manual_cols = [
    "word",
    "ipa",
    "i_occurrence",
    "auto_guess",
    "phonetic_realization",
    "alignment_status",
]

manual_check_simple = manual_check[manual_cols]

manual_check_simple.to_csv("manual_check_simple_extra_rules.csv", index=False)

print(f"需要手动检查的行：{len(manual_check_simple)} / 共 {len(df)} 行")
print(manual_check_simple["alignment_status"].value_counts())

# %%
from pathlib import Path
import pandas as pd
import unicodedata

input_csv = Path("/Users/liujianing/Desktop/Phonetics Program/manual_check_simple_extra_rules_2.csv")
output_dir = input_csv.parent

df = pd.read_csv(input_csv)

manual_mask = df["phonetic_realization"].notna()
manual_before = df.loc[manual_mask].copy()

IPA_VOWELS = set("ɒɑaɐeəiɪouʊyɛɶæœøʌɔ")


def ipa_tokens(ipa):
    return [t for t in str(ipa).strip().strip("/").split("_") if t]


def token_base_char(token):
    cleaned = "".join(
        ch for ch in str(token)
        if unicodedata.category(ch) != "Mn" and ch not in "ˈˌː/[]_"
    )

    for ch in cleaned:
        if ch in IPA_VOWELS:
            return ch

    for ch in cleaned:
        if ch in set("pbtdkgfvszʃɕʁrlmnŋhjwqxc"):
            return ch

    return cleaned[0] if cleaned else ""


def i_index_from_occurrence(word, occurrence):
    count = 0
    for index, char in enumerate(str(word).lower()):
        if char == "i":
            count += 1
            if count == int(occurrence):
                return index
    return -1


def find_i_like_before(ipa, following_base):
    tokens = ipa_tokens(ipa)
    bases = [token_base_char(t) for t in tokens]

    for i in range(len(bases) - 1, -1, -1):
        if bases[i] in {"i", "ɪ"} and i + 1 < len(bases):
            if bases[i + 1] == following_base:
                return tokens[i]

    return None


def find_i_like_before_any(ipa, following_bases):
    tokens = ipa_tokens(ipa)
    bases = [token_base_char(t) for t in tokens]

    for i in range(len(bases) - 1, -1, -1):
        if bases[i] in {"i", "ɪ"} and i + 1 < len(bases):
            if bases[i + 1] in following_bases:
                return tokens[i]

    return None


def find_ipa_sequence(ipa, base_sequence):
    tokens = ipa_tokens(ipa)
    bases = [token_base_char(t) for t in tokens]

    matches = []
    for i in range(len(bases) - len(base_sequence) + 1):
        if bases[i:i + len(base_sequence)] == base_sequence:
            matches.append(tokens[i:i + len(base_sequence)])

    return matches


def last_i_like_nucleus(ipa):
    for token in reversed(ipa_tokens(ipa)):
        if token_base_char(token) in {"i", "ɪ"}:
            return token
    return None


def extra_rule_from_new_manual_patterns(row):
    word = str(row["word"]).lower()
    ipa = str(row["ipa"])
    i_index = i_index_from_occurrence(word, row["i_occurrence"])

    if i_index < 0:
        return None, None

    left = word[i_index - 1] if i_index > 0 else "#"
    right = word[i_index + 1] if i_index + 1 < len(word) else "#"
    suffix = word[i_index:]

    # ti/si/ci + vowel -> ɕ
    if left in {"t", "s", "c"} and right in {"o", "e", "a"} and "ɕ" in ipa:
        return "[palatal_marker]", "auto_more_palatal_marker"

    # -ier/-ium/-ien/-ia -> [j]
    if suffix.startswith(("ier", "ium", "ien", "ia")) and "j" in ipa and "ɕ" not in ipa:
        return "[j]", "auto_more_glide_j"

    # viet- type
    if suffix.startswith("iet") and word.startswith("viet") and "j" in ipa:
        return "[j]", "auto_more_glide_j"

    # niveau: i = [i], eau = [o]
    if suffix.startswith("iveau"):
        token = find_i_like_before(ipa, "v")
        if token:
            return f"[{token}]", "auto_i_before_eau_niveau"

    # -isk -> [i] or [ɪ]
    if suffix.startswith("isk"):
        for base in ("i", "ɪ"):
            matches = find_ipa_sequence(ipa, [base, "s", "k"])
            if matches:
                return f"[{matches[-1][0]}]", "auto_isk_suffix_i"

    # final -ig -> [ɪ]
    if suffix == "ig":
        token = last_i_like_nucleus(ipa)
        if token and token_base_char(token) == "ɪ":
            return f"[{token}]", "auto_ig_suffix_i"

    # -ik / -iker / -teknik
    if suffix.startswith("ik"):
        token = find_i_like_before(ipa, "k")
        if token:
            return f"[{token}]", "auto_i_before_k"

    # conservative rules: only when old auto_guess is empty
    if pd.isna(row["auto_guess"]):
        if suffix.startswith("in"):
            token = find_i_like_before(ipa, "n")
            if token:
                return f"[{token}]", "auto_i_before_n"

        if suffix.startswith("it"):
            token = find_i_like_before_any(ipa, {"t", "s"})
            if token:
                return f"[{token}]", "auto_i_before_t"

        if suffix.startswith("is"):
            token = find_i_like_before(ipa, "s")
            if token:
                return f"[{token}]", "auto_i_before_s"

        if suffix.startswith("il"):
            token = find_i_like_before(ipa, "l")
            if token:
                return f"[{token}]", "auto_i_before_l"

        if suffix.startswith("id"):
            token = last_i_like_nucleus(ipa)
            if token:
                return f"[{token}]", "auto_i_before_soft_d"

    return None, None


df["new_rule"] = ""

filled_count = 0

for idx, row in df.iterrows():
    # 关键：只处理还没有手动标注的行
    if pd.notna(row["phonetic_realization"]):
        continue

    new_label, new_status = extra_rule_from_new_manual_patterns(row)

    if new_label:
        df.at[idx, "phonetic_realization"] = new_label
        df.at[idx, "alignment_status"] = new_status
        df.at[idx, "new_rule"] = new_status
        filled_count += 1


# 确认手动标注行没有被改
unchanged = df.loc[manual_mask, manual_before.columns].equals(manual_before)
print("手动标注行是否保持不变:", unchanged)

if not unchanged:
    raise ValueError("有手动标注行被改动了，请停止检查。")


auto_filled = df[df["new_rule"] != ""].copy()
remaining_manual = df[df["phonetic_realization"].isna()].copy()

full_output = output_dir / "manual_check_simple_extra_rules_2_more_rules_filled.csv"
auto_output = output_dir / "auto_filled_from_unlabeled_more_rules.csv"
remaining_output = output_dir / "manual_check_simple_extra_rules_2_remaining_manual.csv"

df.to_csv(full_output, index=False)
auto_filled.to_csv(auto_output, index=False)

simple_cols = [
    "word",
    "ipa",
    "i_occurrence",
    "auto_guess",
    "phonetic_realization",
    "alignment_status",
]

remaining_manual[simple_cols].to_csv(remaining_output, index=False)

print(f"自动新填了 {filled_count} 行")
print(f"还需要手动检查 {len(remaining_manual)} 行")
print()
print("新增规则分布：")
print(auto_filled["new_rule"].value_counts())
print()
print("输出文件：")
print(full_output)
print(auto_output)
print(remaining_output)


