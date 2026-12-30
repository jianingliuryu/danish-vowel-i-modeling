"""Turn DanPASS (wav + annotation) into training segments for a CTC phone recogniser.

DanPASS as distributed in monologues.xlsx / dialogues.xlsx (one row per word, columns
filnavn, tid, varighed, ortografi, lydskrift, ...):

  Step 1 – inspect:
    python prepare_danpass.py --table monologues.xlsx --wav-dir monologues_wav --inspect
  Step 2 – build:
    python prepare_danpass.py --table monologues.xlsx --wav-dir monologues_wav --out-dir data \
        --label-column lydskrift --word-segments --speaker-regex '^m_(\\d+)_'

TextGrid input is also supported (--tg-dir instead of --table; then --phone-tier and
--label-mode phone|word-ipa choose the tier and whether an interval is a phone or a word).

Outputs in --out-dir: audio/*.wav (16 kHz mono), manifest.csv (all segments, with split),
train.csv / dev.csv / test.csv, vocab.json (built from train), phone_counts.tsv,
prep_summary.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

import soundfile as sf

from common import (BLANK, TARGET_SR, WORD_SEP, Vocab, apply_phone_map, get_tier, load_audio,
                    load_phone_map, read_textgrid, reduce_phone, tokenize_ipa, write_manifest)

DEFAULT_SILENCE = ["", "sil", "sp", "pau", "pause", "#", "_", "<p:>", "<sil>", "(.)", "spn"]
# character-level normalisation applied before tokenising (ASCII look-alikes -> IPA)
DEFAULT_CHAR_NORM = {"g": "ɡ", ":": "ː", "'": "ˈ"}
# minor diacritics removed by default: devoicing ̥ ̊, raised ̝, lowered ̞, nasal ̃, tie bars
DEFAULT_STRIP = "\u0325\u030A\u031D\u031E\u0303\u0361\u035C"


def find_all_wavs(wav_dirs) -> dict[str, Path]:
    if isinstance(wav_dirs, (str, Path)):
        wav_dirs = [wav_dirs]
    wavs: dict[str, Path] = {}
    for d in wav_dirs:
        for k, v in find_wavs(Path(d)).items():
            wavs.setdefault(k, v)
    return wavs


def find_wavs(wav_dir: Path) -> dict[str, Path]:
    wavs = {}
    for p in wav_dir.rglob("*"):
        if p.suffix.lower() == ".wav" and not p.name.startswith("._"):
            wavs.setdefault(p.stem.lower(), p)
    return wavs


def is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == ""


# --------------------------------------------------------------------------- label -> phones
def clean_label(label: str, args) -> str:
    lab = unicodedata.normalize("NFD", str(label).strip())
    if args.alt_sep and args.alt_sep in lab:          # 'ˈsʌd̥an/ˈsʌd̥n̩' -> first alternative
        lab = lab.split(args.alt_sep)[0]
    if args.char_norm:
        lab = "".join(args.char_norm.get(ch, ch) for ch in lab)
    return lab


def label_to_phones(label: str, args, pmap) -> list[str]:
    lab = clean_label(label, args)
    if args.label_mode == "phone":
        lab = "".join(ch for ch in lab if ch not in args.drop_chars + args.strip_diacritics
                      and (args.keep_stress or ch not in "ˈˌ"))
        phones = [lab] if lab else []
        if args.length == "drop":
            phones = [p.replace("ː", "").replace("ˑ", "") for p in phones]
        if args.stod == "drop":
            phones = [p.replace("ˀ", "") for p in phones]
        elif args.stod == "split":
            phones = [q for p in phones for q in ([p.replace("ˀ", ""), "ˀ"] if "ˀ" in p and p != "ˀ" else [p])]
        phones = [p for p in phones if p]
    else:
        phones = tokenize_ipa(lab, keep_stress=args.keep_stress, stod_mode=args.stod,
                              length_mode=args.length,
                              drop_chars=args.drop_chars + args.strip_diacritics)
    return apply_phone_map(phones, pmap)


# --------------------------------------------------------------------------- annotation readers
# A "unit" is (start, end, phones, word_id):
#   phones None -> pause / silence;  phones [] -> speech we have no usable label for
#   (it always ends the current utterance so unlabeled audio never sneaks into a segment).
def units_from_textgrid(tg, args, pmap):
    tier = get_tier(tg, args.phone_tier)
    if tier["class"] != "IntervalTier":
        raise ValueError(f"tier {args.phone_tier!r} is not an IntervalTier")
    words = None
    if args.label_mode == "phone" and args.word_tier:
        words = [(a, b) for a, b, lab in get_tier(tg, args.word_tier)["entries"]
                 if lab.strip().lower() not in args.silence_labels]
    units = []
    for a, b, lab in tier["entries"]:
        if lab.strip().lower() in args.silence_labels:
            units.append((a, b, None, None))
            continue
        phones = label_to_phones(lab, args, pmap)
        if args.label_mode == "word-ipa":
            wid = (a, b)
        elif words is not None:
            mid = (a + b) / 2
            wid = next((w for w in words if w[0] <= mid < w[1]), None)
        else:
            wid = None
        units.append((a, b, phones, wid))
    return units


def load_table(paths, args=None):
    """Read one or more annotation tables; adds a 'corpus' column (table file name)."""
    import pandas as pd
    if isinstance(paths, (str, Path)):
        paths = [paths]
    dfs = []
    for path in paths:
        p = Path(path)
        df = pd.read_excel(p, sheet_name=0) if p.suffix.lower() in (".xlsx", ".xls") \
            else pd.read_csv(p, sep=None, engine="python")
        if args is not None:
            need = [args.file_column, args.time_column, args.dur_column, args.orth_column, args.label_column]
            miss = [c for c in need if c not in df.columns]
            if miss:
                sys.exit(f"{p.name}: columns {miss} not found; available: {list(df.columns)}")
        df["corpus"] = p.stem
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def units_from_table_rows(rows, args, pmap, stats):
    units = []
    for r in rows:
        a = float(r[args.time_column])
        b = a + float(r[args.dur_column])
        orth = r.get(args.orth_column)
        lab = r.get(args.label_column)
        orth_s = "" if is_missing(orth) else str(orth).strip()
        if orth_s == "" or orth_s.startswith(tuple(args.pause_prefixes)):
            units.append((a, b, None, None))
            stats["pause"] += 1
            continue
        if is_missing(lab):
            units.append((a, b, [], None))
            stats["word_without_label"] += 1
            continue
        phones = label_to_phones(str(lab), args, pmap)
        if not phones:
            stats["label_empty_after_cleaning"] += 1
        else:
            stats["word"] += 1
        units.append((a, b, phones, (a, b)))
    return units


def iter_sources(args, pmap, wavs, skipped, stats):
    """Yield (stem, wav_path, units) for every annotated recording that has a wav."""
    if args.table:
        df = load_table(args.table, args)
        if df[args.file_column].duplicated().any():
            dup = df.groupby(args.file_column)["corpus"].nunique()
            if (dup > 1).any():
                sys.exit(f"recording names occur in several tables: {dup[dup > 1].index[:5].tolist()}")
        for stem, g in df.groupby(args.file_column, sort=True):
            wav = wavs.get(str(stem).lower())
            if wav is None:
                skipped.append(f"{stem}: no wav")
                continue
            rows = g.sort_values(args.time_column).to_dict("records")
            yield str(stem), wav, units_from_table_rows(rows, args, pmap, stats), str(g["corpus"].iloc[0])
    else:
        tgs = sorted(set(Path(args.tg_dir).rglob("*.TextGrid")) | set(Path(args.tg_dir).rglob("*.textgrid")))
        for tg_path in tgs:
            wav = wavs.get(tg_path.stem.lower())
            if wav is None:
                skipped.append(f"{tg_path.name}: no wav")
                continue
            try:
                units = units_from_textgrid(read_textgrid(tg_path), args, pmap)
            except (KeyError, ValueError) as e:
                skipped.append(f"{tg_path.name}: {e}")
                continue
            yield tg_path.stem, wav, units, "textgrid"


# --------------------------------------------------------------------------- inspect
def print_inventory(labels: collections.Counter, args, title: str):
    chars = collections.Counter()
    for lab, c in labels.items():
        for ch in clean_label(lab, args):
            chars[ch] += c
    print(f"\n{title}: {len(labels)} distinct labels, {sum(labels.values())} tokens")
    print("  most common:", labels.most_common(30))
    special = {s: sum(c for l, c in labels.items() if s in l) for s in "/[]()?*%<>{}"}
    print("  labels containing special characters:", {k: v for k, v in special.items() if v})
    for s in [k for k, v in special.items() if v][:4]:
        ex = [l for l in labels if s in l][:8]
        print(f"    e.g. with {s!r}: {ex}")
    print("\nCharacters after normalisation (codepoint, name, count):")
    for ch, c in chars.most_common():
        print(f"  {ch!r:6} U+{ord(ch):04X} {unicodedata.name(ch, '?'):45} {c}")
    print("\nTokenizer preview (label -> phones):")
    rng = random.Random(0)
    sample = [l for l, _ in labels.most_common(12)] + rng.sample(sorted(labels), min(12, len(labels)))
    for lab in sample:
        print(f"  {lab!r:24} -> {label_to_phones(lab, args, load_phone_map(args.phone_map))}")


def inspect(args):
    wavs = find_all_wavs(args.wav_dir) if args.wav_dir else {}
    print(f"{len(wavs)} wav files under {args.wav_dir}")
    if wavs:
        ex = next(iter(wavs.values()))
        info = sf.info(str(ex))
        print(f"  e.g. {ex.name}: {info.samplerate} Hz, {info.channels} channel(s), {info.duration:.1f} s")
        chans = collections.Counter(sf.info(str(p)).channels for p in wavs.values())
        print(f"  channel counts over all wavs: {dict(chans)}")
    if args.table:
        df = load_table(args.table, args)
        print(f"\ntables {args.table}: {len(df)} rows, rows per table {df['corpus'].value_counts().to_dict()}")
        files = sorted(df[args.file_column].astype(str).unique())
        have = [f for f in files if f.lower() in wavs]
        print(f"  {len(files)} recordings in table, {len(have)} have a wav; "
              f"missing e.g. {[f for f in files if f.lower() not in wavs][:8]}")
        print(f"  wavs without annotation: {sorted(set(wavs) - {f.lower() for f in files})[:8]}")
        orth = df[args.orth_column].astype(str)
        pauses = df[args.orth_column].isna() | orth.str.strip().str.startswith(tuple(args.pause_prefixes))
        words = df[~pauses]
        print(f"  word rows: {len(words)}, pause/silence rows: {int(pauses.sum())}, "
              f"word rows without {args.label_column!r}: {int(words[args.label_column].isna().sum())}")
        dur = df.groupby(args.file_column).apply(lambda g: (g[args.time_column] + g[args.dur_column]).max())
        print(f"  total recording time: {dur.sum() / 3600:.2f} h; speech (word rows): "
              f"{words[args.dur_column].sum() / 3600:.2f} h")
        if args.speaker_regex:
            spk = collections.Counter(re.search(args.speaker_regex, f).group(1) if re.search(args.speaker_regex, f)
                                      else "<NO MATCH>" for f in files)
            print(f"  speakers from --speaker-regex: {len(spk)} -> {dict(sorted(spk.items()))}")
        labels = collections.Counter(str(x).strip() for x in words[args.label_column].dropna())
        print_inventory(labels, args, f"Column {args.label_column!r}")
        print("\nFirst word rows:")
        cols = [args.file_column, args.time_column, args.dur_column, args.orth_column, args.label_column]
        print(words[cols].head(12).to_string())
        return
    tgs = sorted(set(Path(args.tg_dir).rglob("*.TextGrid")) | set(Path(args.tg_dir).rglob("*.textgrid")))
    print(f"{len(tgs)} TextGrid files")
    for tg_path in tgs[: args.inspect_files]:
        tg = read_textgrid(tg_path)
        print(f"\n=== {tg_path.name}  ({tg['xmax'] - tg['xmin']:.1f} s)")
        for t in tg["tiers"]:
            labs = [e[-1] for e in t["entries"] if e[-1].strip()]
            print(f"  tier {t['name']!r:28} {t['class']:13} {len(t['entries']):6} entries; first: {labs[:12]}")
    if args.phone_tier:
        labels = collections.Counter()
        for tg_path in tgs:
            try:
                tier = get_tier(read_textgrid(tg_path), args.phone_tier)
            except KeyError:
                continue
            labels.update(e[-1].strip() for e in tier["entries"] if e[-1].strip().lower() not in args.silence_labels)
        print_inventory(labels, args, f"Tier {args.phone_tier!r}")


# --------------------------------------------------------------------------- segmentation
def utterance_segments(units, args):
    """Group consecutive labelled units; split at pauses >= min_pause, unlabeled speech,
    time gaps >= min_pause, or when the segment would exceed max_dur."""
    segs, cur = [], []

    def flush():
        if cur:
            segs.append(list(cur))
            cur.clear()

    for u in units:
        a, b, phones, _ = u
        if phones is None:
            if b - a >= args.min_pause:
                flush()
            continue
        if not phones:              # speech without usable label: never include it
            flush()
            continue
        if cur and (a - cur[-1][1] >= args.min_pause or b - cur[0][0] > args.max_dur):
            flush()
        cur.append(u)
    flush()

    has_words = args.table or args.label_mode == "word-ipa" or bool(args.word_tier)
    out = []
    for seg in segs:
        start, end = seg[0][0], seg[-1][1]
        if end - start < args.min_dur:
            continue
        phones, prev_w = [], object()
        for _, _, ph, wid in seg:
            new_word = wid is None or wid != prev_w
            if args.word_sep and has_words and phones and new_word and phones[-1] != WORD_SEP:
                phones.append(WORD_SEP)
            phones.extend(p for p in ph if (args.word_sep and has_words) or p != WORD_SEP)
            prev_w = wid
        out.append((start, end, phones))
    return out


def word_segments(units, args):
    """One segment per labelled word."""
    by_word = collections.OrderedDict()
    for a, b, phones, wid in units:
        if not phones or wid is None:
            continue
        by_word.setdefault(wid, []).append((a, b, phones))
    out = []
    for parts in by_word.values():
        start, end = parts[0][0], parts[-1][1]
        if end - start < args.min_word_dur:
            continue
        phones = [p for _, _, ph in parts for p in ph if p != WORD_SEP]
        if phones:
            out.append((max(0.0, start - args.word_pad), end + args.word_pad, phones))
    return out


def merge_rare_phones(rows, min_count: int) -> dict[str, str]:
    """Map phones seen fewer than min_count times (utterance segments) to a simpler,
    frequent form: drop diacritics, then length. Rewrites rows in place."""
    if min_count <= 0:
        return {}
    counts = collections.Counter(p for r in rows if r["type"] == "utt"
                                 for p in r["phones"].split() if p != WORD_SEP)
    mapping = {}
    for tok, c in counts.items():
        if c >= min_count:
            continue
        for cand in reduce_phone(tok):
            if counts.get(cand, 0) >= min_count:
                mapping[tok] = cand
                break
    if mapping:
        for r in rows:
            r["phones"] = " ".join(mapping.get(p, p) for p in r["phones"].split())
    return mapping


# --------------------------------------------------------------------------- split
def speaker_of(stem: str, args) -> str:
    if not args.speaker_regex:
        return stem
    m = re.search(args.speaker_regex, stem)
    if not m:
        sys.exit(f"--speaker-regex {args.speaker_regex!r} does not match file name {stem!r}")
    return m.group(1)


def assign_splits(rows, args):
    """Speaker-disjoint split. --test-speakers / --dev-speakers are fixed; a set that is not
    given is filled automatically (random speakers, ~test_frac / dev_frac of the speech)."""
    dur = collections.Counter()
    for r in rows:
        if r["type"] == "utt":
            dur[r["speaker"]] += float(r["dur"])
    total = sum(dur.values())
    test, dev = set(args.test_speakers or []), set(args.dev_speakers or [])
    unknown = (test | dev) - set(dur)
    if unknown:
        print(f"WARNING: speakers {sorted(unknown)} given for test/dev do not occur in the data")
    if test & dev:
        sys.exit(f"speakers in both test and dev: {sorted(test & dev)}")
    pool = [s for s in sorted(dur) if s not in test | dev]
    random.Random(args.seed).shuffle(pool)
    for target, frac, given in ((test, args.test_frac, args.test_speakers), (dev, args.dev_frac, args.dev_speakers)):
        if given:
            continue
        acc = 0.0
        while pool and acc < frac * total:
            s = pool.pop()
            target.add(s)
            acc += dur[s]
    for r in rows:
        r["split"] = "test" if r["speaker"] in test else "dev" if r["speaker"] in dev else "train"


# --------------------------------------------------------------------------- main
def build(args):
    out = Path(args.out_dir)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    pmap = load_phone_map(args.phone_map)
    wavs = find_all_wavs(args.wav_dir)
    rows, skipped, stats = [], [], collections.Counter()
    for stem, wav, units, corpus in iter_sources(args, pmap, wavs, skipped, stats):
        info = sf.info(str(wav))
        if info.channels > 1 and args.channel == "mix":
            print(f"WARNING {wav.name} has {info.channels} channels and is mixed down; "
                  f"use --channel if each speaker is on its own channel")
        audio = load_audio(wav, TARGET_SR, args.channel)
        spk = speaker_of(stem, args)
        segs = [("utt", s) for s in utterance_segments(units, args)]
        if args.word_segments:
            segs += [("word", s) for s in word_segments(units, args)]
        for k, (typ, (a, b, phones)) in enumerate(segs):
            i0, i1 = int(a * TARGET_SR), min(len(audio), int(b * TARGET_SR))
            if i1 - i0 < int(0.05 * TARGET_SR) or not phones:
                continue
            seg_id = f"{stem}_{typ}{k:05d}"
            path = out / "audio" / f"{seg_id}.wav"
            sf.write(str(path), audio[i0:i1], TARGET_SR, subtype="PCM_16")
            rows.append({"id": seg_id, "path": str(path.resolve()), "speaker": spk, "source": stem, "corpus": corpus,
                         "type": typ, "start": f"{a:.3f}", "end": f"{b:.3f}",
                         "dur": f"{(i1 - i0) / TARGET_SR:.3f}", "phones": " ".join(phones)})
        print(f"  {stem}: {sum(1 for t, _ in segs if t == 'utt')} utterances, "
              f"{sum(1 for t, _ in segs if t == 'word')} words", flush=True)
    if not rows:
        sys.exit("no segments produced; run with --inspect and check the options\n" + "\n".join(skipped[:10]))
    merged = merge_rare_phones(rows, args.min_phone_count)
    assign_splits(rows, args)
    write_manifest(out / "manifest.csv", rows)
    for split in ("train", "dev", "test"):
        write_manifest(out / f"{split}.csv", [r for r in rows if r["split"] == split])

    counts = {s: collections.Counter() for s in ("train", "dev", "test")}
    for r in rows:
        if r["type"] == "utt":
            counts[r["split"]].update(p for p in r["phones"].split() if p != WORD_SEP)
    phones = sorted(counts["train"], key=lambda p: (-counts["train"][p], p))
    vocab = Vocab([BLANK, WORD_SEP] + phones)
    vocab.save(out / "vocab.json")
    with open(out / "phone_counts.tsv", "w", encoding="utf-8") as f:
        f.write("phone\ttrain\tdev\ttest\tcodepoints\n")
        allp = sorted(set().union(*counts.values()), key=lambda p: -sum(c[p] for c in counts.values()))
        for p in allp:
            cps = " ".join(f"U+{ord(c):04X}" for c in p)
            f.write(f"{p}\t{counts['train'][p]}\t{counts['dev'][p]}\t{counts['test'][p]}\t{cps}\n")

    summary = {"segments": collections.Counter(f"{r['split']}/{r['type']}" for r in rows),
               "hours_utt": {s: round(sum(float(r['dur']) for r in rows if r['split'] == s and r['type'] == 'utt') / 3600, 3)
                             for s in ("train", "dev", "test")},
               "speakers": {s: sorted({r['speaker'] for r in rows if r['split'] == s}) for s in ("train", "dev", "test")},
               "word_rows": dict(stats),
               "auto_merged_rare_phones": merged,
               "n_phones_train": len(phones),
               "phones_missing_from_train": sorted((set(counts["dev"]) | set(counts["test"])) - set(counts["train"])),
               "rare_train_phones(<20)": [p for p in phones if counts["train"][p] < 20],
               "skipped": skipped,
               "args": {k: v for k, v in vars(args).items() if k != "char_norm"}}
    (out / "prep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("segments", "hours_utt", "speakers", "word_rows",
                                              "auto_merged_rare_phones", "n_phones_train",
                                              "phones_missing_from_train", "rare_train_phones(<20)")},
                     ensure_ascii=False, indent=1))
    if skipped:
        print(f"{len(skipped)} recordings skipped (see prep_summary.json), e.g. {skipped[:5]}")
    print(f"\nwrote {len(rows)} segments to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--table", nargs="+", help="annotation table(s) (.xlsx/.csv), one row per word (DanPASS format)")
    src.add_argument("--tg-dir", help="folder with TextGrid files")
    ap.add_argument("--wav-dir", nargs="+", help="folder(s) with the wav files (searched recursively)")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--inspect", action="store_true", help="print annotation / label inventory and exit")
    ap.add_argument("--inspect-files", type=int, default=3)
    # table columns (DanPASS defaults)
    ap.add_argument("--file-column", default="filnavn")
    ap.add_argument("--time-column", default="tid")
    ap.add_argument("--dur-column", default="varighed")
    ap.add_argument("--orth-column", default="ortografi")
    ap.add_argument("--label-column", default="lydskrift", help="column with the phonetic transcription")
    ap.add_argument("--pause-prefixes", nargs="*", default=["+"], help="orthography values that mark a pause")
    # TextGrid options
    ap.add_argument("--phone-tier", help="(TextGrid) tier with the phonetic transcription")
    ap.add_argument("--word-tier", help="(TextGrid, phone mode) tier with word intervals")
    ap.add_argument("--label-mode", choices=["phone", "word-ipa"], default="word-ipa")
    ap.add_argument("--silence-labels", nargs="*", default=DEFAULT_SILENCE)
    # label processing
    ap.add_argument("--phone-map", help="TSV source<TAB>target to rename / merge / delete phones")
    ap.add_argument("--alt-sep", default="/", help="labels 'a/b' with alternatives keep the first one")
    ap.add_argument("--no-char-norm", action="store_true", help="do not map ASCII g : ' to IPA ɡ ː ˈ")
    ap.add_argument("--keep-stress", action="store_true", help="keep ˈ ˌ as separate tokens (default: drop)")
    ap.add_argument("--stod", choices=["split", "attach", "drop"], default="split",
                    help="stød ˀ as its own token (default), attached to the phone (iˀ), or removed")
    ap.add_argument("--drop-stod", action="store_true", help="same as --stod drop")
    ap.add_argument("--strip-diacritics", default=DEFAULT_STRIP,
                    help="diacritics removed before tokenising (default: ̥ ̊ ̝ ̞ ̃ and tie bars)")
    ap.add_argument("--keep-diacritics", action="store_true", help="do not strip any diacritics")
    ap.add_argument("--min-phone-count", type=int, default=20,
                    help="phones rarer than this are mapped to a simpler frequent form (0 = off)")
    ap.add_argument("--length", choices=["split", "attach", "drop"], default="split",
                    help="length ː as its own token (default), attached to the vowel (iː), or removed")
    ap.add_argument("--drop-length", action="store_true", help="same as --length drop")
    ap.add_argument("--drop-chars", default=".-_()[]{}<>?!*#%=,+", help="characters deleted from labels")
    ap.add_argument("--no-word-sep", dest="word_sep", action="store_false", help="no | between words")
    # segmentation / split
    ap.add_argument("--min-pause", type=float, default=0.15, help="pause (s) that ends an utterance segment")
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--min-dur", type=float, default=0.3)
    ap.add_argument("--word-segments", action="store_true", help="also cut single-word segments")
    ap.add_argument("--word-pad", type=float, default=0.02)
    ap.add_argument("--min-word-dur", type=float, default=0.1)
    ap.add_argument("--channel", default="mix", help="'mix' or channel index for multi-channel wavs")
    ap.add_argument("--speaker-regex", help="regex on the recording name; group 1 = speaker id")
    ap.add_argument("--test-speakers", nargs="*")
    ap.add_argument("--dev-speakers", nargs="*")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--dev-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.silence_labels = [s.lower() for s in args.silence_labels]
    args.char_norm = {} if args.no_char_norm else DEFAULT_CHAR_NORM
    if args.drop_stod:
        args.stod = "drop"
    if args.drop_length:
        args.length = "drop"
    if args.keep_diacritics:
        args.strip_diacritics = ""
    if args.table:
        args.label_mode = "word-ipa"
    if args.inspect:
        inspect(args)
        return
    if not args.wav_dir or (args.tg_dir and not args.phone_tier):
        sys.exit("--wav-dir (and --phone-tier for TextGrids) are required; run --inspect first")
    if not args.speaker_regex and not (args.test_speakers or args.dev_speakers):
        print("WARNING: no --speaker-regex; every recording is treated as a different speaker. "
              "If a speaker has several recordings this leaks speakers across splits.")
    build(args)


if __name__ == "__main__":
    main()
