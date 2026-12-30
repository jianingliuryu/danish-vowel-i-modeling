# LLM prompting: open-weight LLMs on Danish ⟨i⟩

Five Ministral-3 models predict the pronunciation of a written ⟨i⟩ from its spelling, on the
same five folds as the CNN, so every word is tested with the same training data. The question
is whether LLMs show the same pull towards the major value of a spelling context as the
supervised models.

## Method

* **Task**: a 9-way multiple choice per written ⟨i⟩ (marked as `tr<i>sk`):
  [i] [ɪ] [e] [ḭː] [iː] [palatal_marker] [j] [æ] other. Labels outside the first eight
  (< 2% of the targets) are scored as *other*.
* **Scoring**: no text is generated. The prediction is the option letter with the highest
  next-token probability; `option_mass` records how much probability the nine letters get.
  Option order is shuffled per target (seed 42).
* **Folds**: the word → fold assignment is read from the CNN output file, so all 39,478
  targets are in the same fold as in the CNN experiment. Demonstrations are drawn only from
  the training folds and never contain the target word.
* **Major value** of a spelling context (left letter class + up to three letters to the
  right): the unique most frequent label among the training-fold word types, if the context
  has at least five types.

| Tag | Hugging Face model | Note |
|---|---|---|
| `ministral3_8b_base` | `mistralai/Ministral-3-8B-Base-2512` | base model, plain-text prompt |
| `munin_ministral3_8b` | `danish-foundation-models/munin-ministral3-8B` | Danish SFT of the 8B base, chat template, thinking off |
| `ministral3_8b_inst` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | SFT + RL, chat template |
| `ministral3_14b_base` | `mistralai/Ministral-3-14B-Base-2512` | base model, plain-text prompt |
| `ministral3_14b_inst` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | SFT + RL, chat template |

| Condition | Prompt |
|---|---|
| `context_kshot` | label descriptions + 8 demonstrations from the same spelling context |
| `context_kshot_rules` | the same + four Danish spelling-to-sound tendencies (in the script) |
| `balanced_kshot` | 8 same-context demonstrations, up to half of them minor words |
| `desc_only` | label descriptions only, no demonstrations |

If a context has fewer than 8 other training words, demonstrations are drawn at random
(`demo_fallback` in the output).

## Files

| File | Description |
|---|---|
| `eval_ministral3_5fold.py` | Runs the models; one CSV per model × fold × condition with the prediction and the probability of every option. Finished files are skipped, half-finished ones resumed. |
| `summarize_5fold.py` | 5-fold summary, McNemar tests, predicted-label distribution and CNN-vs-LLM cases. The CNN predictions are mapped to the same 9 classes. |
| `outputs/analysis/` | Tables written by `summarize_5fold.py`. |
| `outputs/5fold_aligned/` | Raw outputs (100 CSVs, not in the repository; see below). |

## Setup

```bash
pip install -r requirements.txt
export HF_TOKEN=...          # or a Colab secret named HF_TOKEN; never put the token in the code
```

The runs used a Colab A100 (40 and 80 GB) in bf16. The 14B models need about 30 GB; on a
GPU with less than 60 GB their batch size is capped at 8.

## Run

```bash
python eval_ministral3_5fold.py \
    --data ../data/lexicon/final_labeled_dataset.csv \
    --cnn-folds ../02_g2p/cnn/03_all_predictions_with_consistency.csv \
    --out-dir outputs/5fold_aligned \
    --conditions context_kshot context_kshot_rules balanced_kshot desc_only
```

`--models` and `--folds` select a subset, e.g. `--models ministral3_14b_inst --folds 3 4 5`
to resume after a Colab session ended. In Colab:

```python
from google.colab import drive; drive.mount("/content/drive")
!pip install -q -r requirements.txt
!python eval_ministral3_5fold.py --data <...>/final_labeled_dataset.csv \
    --cnn-folds <...>/03_all_predictions_with_consistency.csv --out-dir <...>/5fold_aligned \
    --conditions desc_only balanced_kshot --models ministral3_14b_inst
```

Summary:

```bash
python summarize_5fold.py --llm-dir outputs/5fold_aligned \
    --cnn ../02_g2p/cnn/03_all_predictions_with_consistency.csv --out-dir outputs/analysis
```

## Metrics

Accuracy, macro and weighted F1 over all targets; major and minor error rate over targets
whose context has a major value; **M2M**: the share of minor-word errors that are the major
value of the context. LLM and CNN rows are matched by their row in
`final_labeled_dataset.csv` (`row_id` = `dataset_row_index`), so homographs with several
pronunciations are compared row by row.

## Raw outputs

`outputs/5fold_aligned/` (5 models × 5 folds × 4 conditions) is too large for the repository.
It is archived at: `<link to ERDA / Zenodo>`. Download and unpack it into
`outputs/5fold_aligned/` to rerun `summarize_5fold.py` without a GPU.
