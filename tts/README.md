# Danish ⟨i⟩ in TTS: phone recognizers and evaluation pipeline

Code for Experiment 2 of the thesis: how TTS models pronounce Danish orthographic ⟨i⟩.
Every TTS recording is transcribed into IPA by phone recognizers fine-tuned on DanPASS,
the vowel at each target ⟨i⟩ is compared with the reference dictionary, and human read
speech from the NST corpus is passed through the same pipeline as a reference.

## Pipeline

```
Word list     lexicon ─▶ build_full_set.py ─▶ full_tts_input.csv + full_targets.csv
TTS audio     full_tts_input.csv ─▶ generate_tts.py (models.py) ─▶ wavs_full/<model>/ + manifest
Recognizers   prepare_danpass.py ─┬───────────────────────────────▶ train_ctc.py ─▶ evaluate.py
                                  └ make_pretrain_list.py ─▶ pretrain_ssl.py ─┘
Human ref.    build_nst_control.py ─▶ NST manifest
Transcribe    transcribe.py (fine-tuned)  ─▶ to_pr_format.py ─┐
              pr_run.py (off-the-shelf)   ───────────────────┴▶ pr_score.py ─▶ file_scores.csv
Analysis      file_scores.csv ─▶ eval_tts_classification.py, analyze_majority.py,
                                 analyze_tts.py, analyze_nst.py, compare_cnn_tts.py
```

## Files

| File | Description |
|---|---|
| `build_full_set.py` | From the labeled lexicon: the TTS word list (`full_tts_input.csv`) and one scoring target per written ⟨i⟩ and dictionary pronunciation (`full_targets.csv`), with the position of the target vowel in the IPA, stress, proper noun and homograph flags. ⟨i⟩ that is not an independent vowel (glide, palatal marker, silent, unresolved) or cannot be located in the IPA is marked not scorable and counts only towards whole-word PER. |
| `generate_tts.py` | Synthesizes every word with one TTS model, in the carrier sentence *Han sagde X to gange.* (no written ⟨i⟩) and/or in isolation, with a fixed voice prompt and fixed seeds; writes the wavs and a manifest. Reads only `item_id` and `word`, never the gold labels. Needs `models.py` (model registry and loaders). |
| `common.py`, `ctc_infer.py` | Shared code: TextGrid reading, IPA tokenization, phone map, audio I/O, vocabulary, alignment; batching and greedy CTC inference. |
| `prepare_danpass.py` | Cuts DanPASS (word table + wav) into utterance and single-word segments, converts the transcriptions to phones, builds speaker-disjoint train/dev/test manifests and `vocab.json`. |
| `phone_map_danpass.tsv` | Manual merges for rare symbols and typos in DanPASS. The last line maps the control character U+007F to nothing; do not edit the file in a text editor that drops it. |
| `make_pretrain_list.py` | Lists the NST training audio (channel 1, 16 kHz, 1–20 s) for self-supervised pretraining. |
| `pretrain_ssl.py` | Continued wav2vec 2.0 pretraining (contrastive + diversity loss) on unlabeled audio. |
| `train_ctc.py` | Adds a new CTC output layer over the DanPASS phones and fine-tunes: full, LoRA, frozen layers or head only. |
| `evaluate.py` | PER, per-phone precision/recall, confusion matrix and a report for chosen vowels on any manifest with `path` and `phones` columns. |
| `transcribe.py` | Transcribes a folder of wavs (any sample rate) with a fine-tuned recognizer; optional frame-level log-probabilities. |
| `build_nst_control.py` | Selects NST recordings that contain a TTS target word (`nst_word`: the word alone; `nst_sent`: inside a sentence) and writes a manifest in the TTS format. |
| `to_pr_format.py` | Converts `transcribe.py` output into the common recognizer-output format. |
| `pr_run.py` | Off-the-shelf phone recognizers: `w2v2_espeak`, `allosaurus`, `zipa`, `powsm`. In the paper, Allosaurus and ZIPA were evaluated on DanPASS only; TTS output was transcribed with `w2v2_espeak` and the four DanPASS fine-tuned models; POWSM was not used. |
| `pr_score.py` | Aligns recognizer output with the dictionary IPA (semi-global alignment, so the carrier sentence is not counted), finds the vowel heard at each target ⟨i⟩ and writes `file_scores.csv`. For homographs, the closest listed pronunciation is used. |
| `eval_tts_classification.py` | Scores each TTS model × recognizer like a G2P classifier (accuracy, macro-F1, per class), consensus of the four DanPASS recognizers, error analysis and the consistency analysis of the CNN study. |
| `analyze_majority.py` | Major/minor analysis: how often minor targets are heard as the major value of their spelling context, with NST as baseline, bootstrap CIs and McNemar tests. |
| `compare_cnn_tts.py` | Tests whether the TTS models and the CNN G2P model fail on the same minor words. |
| `analyze_tts.py`, `analyze_nst.py` | Quick summaries of TTS and NST results on stressed targets. |
| `Select_Wordlist_DDO.py` | Stratified sample of 1,000 words for which DDO recordings were requested. |
| `run_ssl_pipeline.sh` | NST pretraining → LoRA fine-tuning → DanPASS dev evaluation → transcription and scoring of NST and TTS audio with the best recognizer. Finished steps are skipped on a rerun. |
| `run_nst_control.sh` | Transcribes and scores the NST human reference with the fine-tuned recognizers and wav2vec2-eSpeak. |

## Setup

```bash
pip install -r requirements.txt
```

Training needs a GPU; bf16 mixed precision is used when available. The backends of
`pr_run.py` other than `w2v2_espeak` are optional (see `requirements.txt`).

## Data

No audio or corpus files are included.

* **Reference pronunciation dictionary** (gold labels): the original table by Ruben
  Schachtenhaufen is in `data/`. The labeled lexicon used by the scripts
  (`data/lexicon/final_labeled_dataset.csv`, one row per written ⟨i⟩) and the TTS target
  table (`full_set/full_targets.csv`) are derived from it.
* **DanPASS** (recognizer training and testing): https://danpass.hum.ku.dk/. The sound
  files are password-protected; access for non-commercial use is given on request, crediting
  the copyright holder.
* **NST Danish ASR Database (16 kHz, reorganized)**, CC0, National Library of Norway
  (Språkbanken), https://www.nb.no/sprakbanken/ressurskatalog/en/oai-nb-no-sbr-55/
  (hdl:21.11146/55). `lydfiler_16_1.tar.gz` (channel 1) is used for self-supervised
  pretraining; `supplement_dk.tar.xz` with `metadata_dk_csv.zip` for the human reference.
* **Den Danske Ordbog (DDO)** word recordings (external evaluation of the recognizers):
  copyrighted by DSL, https://ordnet.dk/ddo/. Not included.

The analysis scripts expect this layout under the project root (all paths can be changed
with options):

```
data/lexicon/final_labeled_dataset.csv   reference lexicon (word, i_index, gold_label, source_id, ...)
full_set/full_targets.csv                TTS targets, built by build_full_set.py (item_id, word, occ, variant, ipa,
                                         target_token, gold_label, phonetic_role, stress, scorable, is_proper,
                                         multiword, homograph, context, source_id)
wavs_full/<tts_model>/manifest_*.csv     TTS manifests: model,item_id,word,condition,rep,seed,text,wav,sr,duration_s,gen_seconds
```

## 0. Synthesize the TTS audio

Build the word list and the scoring targets from the labeled lexicon:

```bash
python build_full_set.py --lexicon data/lexicon/final_labeled_dataset.csv --out full_set
```

Thesis numbers: 29,891 words; 38,714 written ⟨i⟩, of which 32,621 are scorable for the
target vowel (9,946 stressed, 22,657 unstressed, 18 unclear); 2,283 proper nouns.

`full_set/full_tts_input.csv` has one row per word (`item_id`, `word`). In the thesis each of the four
models read each word once, in the carrier sentence only, with the same Danish voice
prompt: 29,891 recordings per model. One shard per GPU:

```bash
for m in chatterbox_v2 chatterbox_v3 roest500 roest350; do
  for k in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$k python generate_tts.py --model $m --input full_set/full_tts_input.csv \
        --out_root wavs_full --conditions carrier --reps 1 \
        --voice_prompt danish_ref.wav --shard $k/4 &
  done
  wait
done
```

Each shard writes `wavs_full/<model>/manifest_<k>of4.csv`; `generation_config.json` records
the model settings, voice prompt, seeds and software versions. Re-running skips existing
wavs. The defaults of the script (`--conditions iso,carrier --reps 3`) are those of the
pilot study.

## 1. Prepare DanPASS

Check the tables, file names and speaker IDs first:

```bash
python prepare_danpass.py --table <danpass>/monologues.xlsx <danpass>/dialogues.xlsx \
    --wav-dir <danpass>/monologues_wav <danpass>/dialogues_wav \
    --speaker-regex '<regex, group 1 = speaker id>' --inspect
```

Build the monologue + dialogue data used by the XLS-R recognizers (speaker split as in the
thesis; all other settings are the defaults):

```bash
python prepare_danpass.py --table <danpass>/monologues.xlsx <danpass>/dialogues.xlsx \
    --wav-dir <danpass>/monologues_wav <danpass>/dialogues_wav \
    --out-dir data_md --word-segments --phone-map phone_map_danpass.tsv \
    --speaker-regex '<regex>' \
    --dev-speakers 002 010 014 015 020 --test-speakers 003 016 018 031
```

Expected result: 65 phones in `vocab.json` (plus blank and word boundary), and

| Split | Utterance segments | Word segments | Utterance audio |
|---|---|---|---|
| Train (18 speakers) | 9,042 | 37,702 | 3.20 h |
| Dev (5) | 2,310 | 9,956 | 0.88 h |
| Test (4) | 2,481 | 9,866 | 0.80 h |

The Røst recognizer was trained on an earlier monologue-only version (`data`: only
`monologues.xlsx`, 11 training speakers, same test speakers).

## 2. Train the recognizers

Settings of the thesis (anything not listed is a default of `train_ctc.py`):

```bash
COMMON="--epochs 60 --patience 8 --speed-perturb 0.9,1.0,1.1"

# DanPASS-Røst (monologue-only data)
python train_ctc.py --base-model CoRal-project/roest-v3-wav2vec2-315m --data-dir data \
    --out-dir runs/roest_v2 $COMMON
# XLS-R, full fine-tuning
python train_ctc.py --base-model facebook/wav2vec2-xls-r-300m --data-dir data_md \
    --out-dir runs/xlsr300m_md --lr 1e-4 $COMMON
# XLS-R, LoRA (rank 16, alpha 32, dropout 0.05)
python train_ctc.py --base-model facebook/wav2vec2-xls-r-300m --data-dir data_md \
    --out-dir runs/xlsr300m_lora_md --lora-r 16 --lr 3e-4 $COMMON
# eSpeak phoneme model, full fine-tuning, output rows warm-started from its own IPA head
python train_ctc.py --base-model facebook/wav2vec2-xlsr-53-espeak-cv-ft --data-dir data_md \
    --out-dir runs/espeak_md --warm-start-head $COMMON
```

XLS-R with continued pretraining on NST, then LoRA (the best recognizer):

```bash
python make_pretrain_list.py --csv <nst>/metadata_csv/NST_dk.csv \
    --audio-root <nst>/train_audio --out pretrain_list.csv
python pretrain_ssl.py --base-model facebook/wav2vec2-xls-r-300m --wav-list pretrain_list.csv \
    --out-dir runs/xlsr300m_nst_ssl --max-steps 10000
python train_ctc.py --base-model runs/xlsr300m_nst_ssl/final --data-dir data_md \
    --out-dir runs/xlsr300m_nst_lora_md --lora-r 16 --lr 3e-4 $COMMON
```

DanPASS test PER (length marks attached to the vowel): XLS-R + NST + LoRA 13.8%,
XLS-R + LoRA 14.7%, XLS-R full 15.0%, Røst full 25.6% (monologue-only data).

## 3. Evaluate the recognizers

```bash
python evaluate.py --model-dir runs/xlsr300m_nst_lora_md/best --manifest data_md/test.csv \
    --out-dir eval/xlsr300m_nst_lora_md_test --focus-phones i iː e eː ɛ ɛː ɪ
```

The same command evaluates any other manifest with `path` and space-separated `phones`
columns, e.g. the DDO word recordings after conversion to that format.

## 4. Human reference (NST)

```bash
python build_nst_control.py --csv <nst>/metadata_csv/supplement_dk.csv \
    --audio-root <nst>/supplement --words full_set/full_targets.csv \
    --out nst_control --project-root .
```

## 5. Transcribe and score

Fine-tuned recognizers (repeat for each recognizer and each TTS model, and for
`nst_control/nst`):

```bash
python transcribe.py --model-dir runs/xlsr300m_nst_lora_md/best \
    --wav-dir wavs_full/chatterbox_v2 --out transcriptions/danpass_xlsr_nst_lora/chatterbox_v2.csv
python to_pr_format.py --transcriptions "transcriptions/danpass_xlsr_nst_lora/*.csv" \
    --manifests "wavs_full/*/manifest_*.csv" --out-dir pr_full --recognizer danpass_xlsr_nst_lora
```

Off-the-shelf eSpeak recognizer:

```bash
python pr_run.py --recognizer w2v2_espeak --manifests "wavs_full/*/manifest_*.csv" \
    --out pr_full/all_w2v2_espeak.csv
```

Scoring:

```bash
python pr_score.py --pred "pr_full/*.csv" --words full_set/full_targets.csv \
    --out pr_full/benchmark --keep_length
python pr_score.py --pred "pr_nst/*.csv" --words full_set/full_targets.csv \
    --out pr_nst/benchmark --keep_length
```

## 6. Analysis

```bash
python eval_tts_classification.py --tts pr_full/benchmark/file_scores.csv \
    --nst pr_nst/benchmark/file_scores.csv --cnn <cnn>/03_all_predictions_with_consistency.csv \
    --out pr_full/eval_cls
python analyze_majority.py --tts pr_full/benchmark/file_scores.csv --nst pr_nst/benchmark/file_scores.csv
python compare_cnn_tts.py --cnn <cnn>/03_all_predictions_with_consistency.csv \
    --tts pr_full/benchmark/file_scores.csv
```

## Run scripts

Steps 2 (NST + LoRA), 3, 5 and the scoring are also bundled in two scripts. Run them from the
project root, or point `ROOT` to it; the Python files are found next to the script:

```bash
ROOT=/path/to/project bash run_ssl_pipeline.sh > ssl_pipeline.log 2>&1
ROOT=/path/to/project bash run_nst_control.sh  > nst_control.log 2>&1
```

Optional environment variables: `VENV` (virtualenv to activate), `NST` (NST folder, default
`$ROOT/data/nst`), `TTS_MODELS` (folders under `wavs_full`, default
`roest500 roest350 chatterbox_v3 chatterbox_v2`), and for `run_nst_control.sh`
`RECOGNIZERS` (`run_dir:name` pairs, default the four DanPASS recognizers) and `VENV_PR`
(separate environment for `pr_run.py`).

## Notes

The human-reference analyses use the `nst_sent` subset, restricted to words with at least
5 phones. NST recordings are matched to target words by spelling only, so homographs are not
separated at that step; `pr_score.py` keeps the listed pronunciation closest to what was
recognized.
