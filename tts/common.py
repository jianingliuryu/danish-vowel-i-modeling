"""Shared helpers: TextGrid parsing, IPA tokenisation, audio I/O, vocab, decoding, scoring."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
BLANK = "<blank>"   # CTC blank; always id 0 (= model pad_token_id)
WORD_SEP = "|"      # word boundary token (ignored when scoring)

STRESS_MARKS = {"ˈ", "ˌ"}
STOD_MARKS = {"ˀ"}
LENGTH_MARKS = {"ː", "ˑ"}
TIE_BARS = {"͡", "͜"}


# --------------------------------------------------------------------------- TextGrid
_TG_TOKEN = re.compile(r'"(?:[^"]|"")*"|\[\d*\]|<exists>|<absent>|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


def _decode_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def read_textgrid(path: str | Path) -> dict:
    """Parse a Praat TextGrid (long or short text format).

    Returns {"xmin", "xmax", "tiers": [{"name", "class", "entries"}]} where entries are
    (start, end, label) for interval tiers and (time, label) for point tiers.
    """
    text = _decode_bytes(Path(path).read_bytes())
    toks = [t for t in _TG_TOKEN.findall(text) if not t.startswith("[")]
    pos = 0

    def nxt():
        nonlocal pos
        t = toks[pos]
        pos += 1
        return t

    def s(t):  # quoted string
        return t[1:-1].replace('""', '"')

    if s(nxt()) != "ooTextFile" or s(nxt()) != "TextGrid":
        raise ValueError(f"{path}: not a TextGrid text file")
    out = {"xmin": float(nxt()), "xmax": float(nxt()), "tiers": []}
    if nxt() != "<exists>":
        return out
    for _ in range(int(nxt())):
        cls, name = s(nxt()), s(nxt())
        float(nxt()), float(nxt())
        n = int(nxt())
        entries = []
        for _ in range(n):
            if cls == "IntervalTier":
                a, b, lab = float(nxt()), float(nxt()), s(nxt())
                entries.append((a, b, lab))
            else:
                t, lab = float(nxt()), s(nxt())
                entries.append((t, lab))
        out["tiers"].append({"name": name, "class": cls, "entries": entries})
    return out


def get_tier(tg: dict, name: str) -> dict:
    for t in tg["tiers"]:
        if t["name"] == name:
            return t
    names = [t["name"] for t in tg["tiers"]]
    raise KeyError(f"tier {name!r} not found; available: {names}")


# --------------------------------------------------------------------------- IPA tokenisation
def tokenize_ipa(text: str, keep_stress=False, keep_stod=True, keep_length=True,
                 drop_chars: str = "", word_sep=True, stod_mode: str | None = None,
                 length_mode: str | None = None) -> list[str]:
    """Split an IPA string into phone tokens.

    Combining diacritics and modifier letters (ː ʰ ...) attach to the preceding phone;
    tie bars join two base symbols into one token; whitespace separates words.
    Stød ˀ: stod_mode 'attach' (part of the phone, e.g. 'iˀ'), 'split' (own token 'ˀ')
    or 'drop'. A diacritic with nothing to attach to is dropped.
    """
    if stod_mode is None:
        stod_mode = "attach" if keep_stod else "drop"
    if length_mode is None:
        length_mode = "attach" if keep_length else "drop"
    SPLIT = (STOD_MARKS if stod_mode == "split" else set()) | (LENGTH_MARKS if length_mode == "split" else set())
    text = unicodedata.normalize("NFD", text)
    tokens: list[str] = []

    def attachable():
        # index of the phone a diacritic should join (skip split-off ː / ˀ tokens)
        i = len(tokens) - 1
        while i >= 0 and tokens[i] in SPLIT:
            i -= 1
        return i if i >= 0 and tokens[i] != WORD_SEP else None

    for wi, word in enumerate(text.split()):
        if wi > 0 and word_sep and tokens and tokens[-1] != WORD_SEP:
            tokens.append(WORD_SEP)
        join_next = False
        for ch in word:
            if ch in drop_chars:
                continue
            if ch in STRESS_MARKS:
                if keep_stress:
                    tokens.append(ch)
                continue
            if ch in STOD_MARKS:
                if stod_mode == "drop":
                    continue
                if stod_mode == "split":
                    if attachable() is not None and ch not in tokens[attachable() + 1:]:
                        tokens.append(ch)
                    continue
            if ch in LENGTH_MARKS:
                if length_mode == "drop":
                    continue
                if length_mode == "split":
                    i = attachable()
                    if i is not None and not any(t in LENGTH_MARKS for t in tokens[i + 1:]):
                        tokens.insert(i + 1, "ː")      # length always directly after the phone
                    continue
            attaches = (unicodedata.combining(ch) != 0
                        or (unicodedata.category(ch) == "Lm" and ch not in STRESS_MARKS))
            if ch in TIE_BARS:
                i = attachable()
                if i is not None:
                    tokens[i] += ch
                    join_next = True
                continue
            if join_next and tokens:
                tokens[-1] += ch
                join_next = False
            elif attaches:
                i = attachable()
                if i is not None:          # orphan diacritics are dropped
                    tokens[i] += ch
            else:
                tokens.append(ch)
    while tokens and tokens[-1] == WORD_SEP:
        tokens.pop()
    return tokens


def reduce_phone(tok: str) -> list[str]:
    """Simpler fallbacks for a rare phone, most specific first."""
    keep = {"\u0329", "\u032F"}           # syllabic ̩ , non-syllabic ̯
    c1 = "".join(ch for ch in tok if not (unicodedata.combining(ch) and ch not in keep)
                 and not (unicodedata.category(ch) == "Lm" and ch not in LENGTH_MARKS))
    c2 = "".join(ch for ch in c1 if ch not in LENGTH_MARKS)
    c3 = "".join(ch for ch in c2 if not unicodedata.combining(ch))
    out = []
    for c in (c1, c2, c3):
        if c and c != tok and c not in out:
            out.append(c)
    return out


def load_phone_map(path: str | Path | None) -> dict[str, list[str]]:
    """TSV 'source<TAB>target'. Empty target deletes the phone; spaces in target split it."""
    if not path:
        return {}
    m = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        src, _, dst = line.partition("\t")
        m[unicodedata.normalize("NFD", src)] = [unicodedata.normalize("NFD", d) for d in dst.split()]
    return m


def apply_phone_map(tokens: list[str], pmap: dict[str, list[str]]) -> list[str]:
    if not pmap:
        return tokens
    out = []
    for t in tokens:
        out.extend(pmap.get(t, [t]))
    return out


# --------------------------------------------------------------------------- audio
def load_audio(path: str | Path, sr: int = TARGET_SR, channel: str | int = "mix") -> np.ndarray:
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] > 1:
        x = x.mean(axis=1) if channel == "mix" else x[:, int(channel)]
    else:
        x = x[:, 0]
    if file_sr != sr:
        g = gcd(int(file_sr), int(sr))
        x = resample_poly(x, sr // g, int(file_sr) // g).astype("float32")
    return x


def normalize_wave(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / np.sqrt(x.var() + 1e-7)


# --------------------------------------------------------------------------- manifest / vocab
def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


class Vocab:
    def __init__(self, tokens: list[str]):
        assert tokens[0] == BLANK, "id 0 must be the CTC blank"
        self.tokens = tokens
        self.idx = {t: i for i, t in enumerate(tokens)}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False, indent=1), encoding="utf-8")

    def encode(self, phones: list[str]) -> list[int]:
        return [self.idx[p] for p in phones if p in self.idx]

    def __len__(self):
        return len(self.tokens)


def greedy_decode(ids: np.ndarray, vocab: Vocab) -> list[str]:
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(vocab.tokens[i])
        prev = i
    return out


# --------------------------------------------------------------------------- scoring
def strip_sep(phones: list[str]) -> list[str]:
    return [p for p in phones if p != WORD_SEP]


def join_length(phones: list[str]) -> list[str]:
    """Re-attach split-off length tokens to the preceding phone ('i', 'ː' -> 'iː') for scoring."""
    out = []
    for p in phones:
        if p in LENGTH_MARKS and out and out[-1] != WORD_SEP and not any(m in out[-1] for m in LENGTH_MARKS):
            out[-1] += "ː"
        elif p in LENGTH_MARKS:
            continue
        else:
            out.append(p)
    return out


def align(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """Levenshtein alignment; returns (ref_phone|None, hyp_phone|None) pairs."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            pairs.append((ref[i - 1], None)); i -= 1
        else:
            pairs.append((None, hyp[j - 1])); j -= 1
    return pairs[::-1]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    return sum(1 for r, h in align(ref, hyp) if r != h)
