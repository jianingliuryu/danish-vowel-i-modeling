# Modeling the phonetic realization of Danish orthographic ⟨i⟩

Code and results for the paper *Modeling the Phonetic Realization of Danish Orthographic ⟨i⟩:
Lexical Prediction and Text-to-Speech* (Jianing Liu, University of Copenhagen).

The study asks how computational systems realize Danish orthographic ⟨i⟩, and whether their
errors on minor (less frequent) pronunciations of a spelling context are pulled towards the
dominant pronunciation of that context. Three experiments share one lexicon and one set of
analysis measures:

| Experiment | Systems | Folder |
|---|---|---|
| 1. Lexical classifiers | SVM, CharCNN, XLM-R | `supervised/`, `analysis/CNN_Consistency.ipynb` |
| 2. Prompted LLMs | five Ministral-3 models (8B/14B Base and Instruct, Munin 8B) × four prompt conditions | `llm_prompting/` |
| 3. Generated speech | four TTS models, transcribed with four DanPASS-fine-tuned phone recognizers | `tts/` |

The lexicon has 39,478 target occurrences of ⟨i⟩ in 29,891 word forms with 25 narrow phonetic
labels. All systems are evaluated on the same word-grouped five-fold split
(`StratifiedGroupKFold`, seed 42).

An overview of the experiments is in [`results/fig_experimental_workflow_acl.pdf`](results/fig_experimental_workflow_acl.pdf).

## Repository structure

```
data_prep/      cleaning_dataset.py: vowel–IPA alignment and label preparation of the lexicon
supervised/     Experiment 1 models
                  svm.py                   SVM (whole word / local context, Count / TF-IDF)
                  cnn_whole_word.py        CharCNN, whole word
                  cnn_local_context.py     CharCNN, local context
                  cnn_whole_stress.py      CharCNN, whole word + stress relation
                  cnn_local_stress.py      CharCNN, local context + stress relation
                  cnn_proper_noun.py       CharCNN + proper-noun feature (local and whole word)
                  xlmr_whole_stress.py     XLM-R, whole word + stress relation
                  requirements.txt
llm_prompting/  Experiment 2: eval_ministral3.py (runs the LLMs), requirements.txt, README.md
tts/            Experiment 3: word list, TTS synthesis, recognizer training, transcription,
                scoring and analysis; requirements.txt; see tts/README.md
analysis/       CNN_Consistency.ipynb       CharCNN error and consistency analysis (Experiment 1)
                summarize_5fold.py          5-fold LLM summary, compared with the CharCNN
                compare_errors_cnn_llm.py   do the LLMs make the same errors as the CharCNN?
                fig_all_systems.py          consistency figure across systems
                fig_experimental_workflow_acl.py   overview figure
                requirements.txt
results/        cnn_consistency_results/    tables 01–30 of the CharCNN analysis
                llms_results/               LLM predictions (5 models × 5 folds × 4 conditions)
                  analysis/                 output of summarize_5fold.py
                  error_patterns/           output of compare_errors_cnn_llm.py
                fig_*.pdf                   figures of the paper
```

## Data

No data or audio are included in this repository.

* **Pronunciation lexicon** (gold labels): provided by Ruben Schachtenhaufen (University of
  Copenhagen). The labeled lexicon `final_labeled_dataset.csv` (one row per written ⟨i⟩),
  which the scripts read, is not included for copyright reasons.
* **DanPASS** (recognizer training and testing): https://danpass.hum.ku.dk/, available on
  request for non-commercial use.
* **NST Danish ASR Database** (human reference and self-supervised pretraining), CC0,
  National Library of Norway (Språkbanken).
* **Den Danske Ordbog (DDO)** word recordings (human baseline): copyrighted by DSL, not
  included.

Details and download links are in `tts/README.md`.

## Running the code

Each code folder has its own `requirements.txt` (`supervised/`, `llm_prompting/`, `tts/`,
`analysis/`), e.g.

```bash
pip install -r supervised/requirements.txt
```

* **Experiment 1**: the scripts in `supervised/` and `analysis/CNN_Consistency.ipynb` read
  `final_labeled_dataset.csv` from the working directory. `CNN_Consistency.ipynb` writes the
  out-of-fold predictions `03_all_predictions_with_consistency.csv`, which the LLM and TTS
  comparisons use for the fold assignment and the CharCNN baseline.
* **Experiment 2**: see `llm_prompting/README.md`. The runs used Colab A100 GPUs in bf16.
  A Hugging Face token is read from the environment (`HF_TOKEN`), never from the code.
* **Experiment 3**: see `tts/README.md` for the full pipeline, from synthesis to scoring.
* **Analysis**: `summarize_5fold.py` and `compare_errors_cnn_llm.py` run on the saved LLM
  predictions in `results/llms_results/` without a GPU.

## License

MIT, see `LICENSE`. The license covers the code only, not the data sources listed above.
