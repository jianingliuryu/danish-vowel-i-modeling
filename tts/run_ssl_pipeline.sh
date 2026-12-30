#!/bin/bash
# NST audio -> continued self-supervised pretraining of XLS-R -> LoRA fine-tuning on DanPASS
# -> evaluation on DanPASS dev, the NST human reference and all TTS output.
# Steps that are already done are skipped, so the script can simply be started again.
#
# Run from the project root (or set ROOT); the code is found next to this script:
#   ROOT=/path/to/project bash run_ssl_pipeline.sh > ssl_pipeline.log 2>&1
#
# Expected under $ROOT (see README):
#   data/nst/lydfiler_16_1.tar.gz, data/nst/metadata_csv/NST_dk.csv   NST training part
#   data_md/                       output of prepare_danpass.py (monologues + dialogues)
#   nst_control/                   output of build_nst_control.py
#   wavs_full/<tts_model>/         TTS wavs + manifest_*.csv
#   full_set/full_targets.csv      TTS target table
# Optional environment variables: NST (NST folder), VENV (virtualenv to activate),
#   TTS_MODELS (space-separated folder names under wavs_full), CUDA_VISIBLE_DEVICES.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${ROOT:-$(pwd)}" && pwd)"
NST="${NST:-$ROOT/data/nst}"
TTS_MODELS="${TTS_MODELS:-roest500 roest350 chatterbox_v3 chatterbox_v2}"
NAME=xlsr300m_nst_lora_md
REC=danpass_xlsr_nst_lora
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
cd "$ROOT"
mkdir -p logs

if [ ! -f "$NST/pretrain_list.csv" ]; then
    echo "=== $(date '+%H:%M') extracting NST training audio (channel 1)"
    mkdir -p "$NST/train_audio"
    tar -xzf "$NST/lydfiler_16_1.tar.gz" -C "$NST/train_audio"
    echo "=== $(date '+%H:%M') listing audio"
    python "$CODE/make_pretrain_list.py" --csv "$NST/metadata_csv/NST_dk.csv" \
        --audio-root "$NST/train_audio" --out "$NST/pretrain_list.csv"
fi

if [ ! -d runs/xlsr300m_nst_ssl/final ]; then
    echo "=== $(date '+%H:%M') self-supervised pretraining (log: logs/xlsr300m_nst_ssl.txt)"
    python "$CODE/pretrain_ssl.py" --base-model facebook/wav2vec2-xls-r-300m --wav-list "$NST/pretrain_list.csv" \
        --out-dir runs/xlsr300m_nst_ssl --max-steps 10000 > logs/xlsr300m_nst_ssl.txt 2>&1
fi

if [ ! -d "runs/$NAME/best" ]; then
    echo "=== $(date '+%H:%M') LoRA fine-tuning on DanPASS (log: logs/$NAME.txt)"
    python "$CODE/train_ctc.py" --base-model runs/xlsr300m_nst_ssl/final --data-dir data_md --out-dir "runs/$NAME" \
        --epochs 60 --patience 8 --speed-perturb 0.9,1.0,1.1 --lora-r 16 --lr 3e-4 > "logs/$NAME.txt" 2>&1
fi
echo "=== $(date '+%H:%M') DanPASS dev evaluation"
python "$CODE/evaluate.py" --model-dir "runs/$NAME/best" --manifest data_md/dev.csv --out-dir "eval/${NAME}_dev" \
    --focus-phones i iː e eː ɛ ɛː ɪ

echo "=== $(date '+%H:%M') NST human reference"
python "$CODE/transcribe.py" --model-dir "runs/$NAME/best" --wav-dir nst_control/nst \
    --out "transcriptions_nst/$REC/nst.csv"
python "$CODE/to_pr_format.py" --transcriptions "transcriptions_nst/$REC/*.csv" --manifests nst_control/manifest.csv \
    --out-dir pr_nst --recognizer "$REC"

echo "=== $(date '+%H:%M') TTS transcription"
for m in $TTS_MODELS; do
    python "$CODE/transcribe.py" --model-dir "runs/$NAME/best" --wav-dir "wavs_full/$m" \
        --out "transcriptions_$NAME/$m.csv"
done
python "$CODE/to_pr_format.py" --transcriptions "transcriptions_$NAME/*.csv" --manifests "wavs_full/*/manifest_*.csv" \
    --out-dir pr_full --recognizer "$REC"

echo "=== $(date '+%H:%M') scoring"
python "$CODE/pr_score.py" --pred "pr_nst/*.csv" --words full_set/full_targets.csv --out pr_nst/benchmark \
    --keep_length > logs/pr_score_nst.txt 2>&1
python "$CODE/pr_score.py" --pred "pr_full/*_danpass_*.csv" "pr_full/*_w2v2_espeak.csv" \
    --words full_set/full_targets.csv --out pr_full/benchmark_compare3 --keep_length > logs/pr_score_tts.txt 2>&1
echo "=== $(date '+%H:%M') results"
python "$CODE/analyze_tts.py" pr_full/benchmark_compare3 pr_nst/benchmark/file_scores.csv
echo "=== ALL DONE $(date '+%H:%M')"
