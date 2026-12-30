#!/bin/bash
# Human read-speech reference: run the recognizers on the NST recordings of the TTS target
# words and score them exactly like the TTS output.
# Prerequisite: nst_control/ built with build_nst_control.py and the recognizers trained
# (runs/<run>/best).
#
# Run from the project root (or set ROOT); the code is found next to this script:
#   ROOT=/path/to/project bash run_nst_control.sh > nst_control.log 2>&1
#
# Optional environment variables:
#   RECOGNIZERS   space-separated "run_dir:recognizer_name" pairs (default: the four DanPASS models)
#   VENV          virtualenv for the fine-tuned recognizers
#   VENV_PR       virtualenv for pr_run.py (default: same as VENV)
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${ROOT:-$(pwd)}" && pwd)"
RECOGNIZERS="${RECOGNIZERS:-roest_v2:danpass_roest xlsr300m_md:danpass_xlsr xlsr300m_lora_md:danpass_xlsr_lora xlsr300m_nst_lora_md:danpass_xlsr_nst_lora}"
activate() { if [ -n "${1:-}" ]; then source "$1/bin/activate"; fi; }
cd "$ROOT"
mkdir -p pr_nst

# fine-tuned recognizers (the same models that were used on the TTS output)
activate "${VENV:-}"
for pair in $RECOGNIZERS; do
    run="${pair%%:*}"; rec="${pair##*:}"
    echo "=== $(date '+%H:%M:%S') $rec"
    python "$CODE/transcribe.py" --model-dir "runs/$run/best" --wav-dir nst_control/nst \
        --out "transcriptions_nst/$rec/nst.csv"
    python "$CODE/to_pr_format.py" --transcriptions "transcriptions_nst/$rec/*.csv" \
        --manifests nst_control/manifest.csv --out-dir pr_nst --recognizer "$rec"
done

# off-the-shelf eSpeak phoneme recognizer
echo "=== $(date '+%H:%M:%S') w2v2_espeak"
activate "${VENV_PR:-${VENV:-}}"
python "$CODE/pr_run.py" --recognizer w2v2_espeak --manifests nst_control/manifest.csv \
    --out pr_nst/nst_w2v2_espeak.csv

echo "=== $(date '+%H:%M:%S') scoring"
activate "${VENV:-}"
python "$CODE/pr_score.py" --pred "pr_nst/*.csv" --words full_set/full_targets.csv --out pr_nst/benchmark --keep_length
echo "=== ALL DONE $(date '+%H:%M:%S')"
