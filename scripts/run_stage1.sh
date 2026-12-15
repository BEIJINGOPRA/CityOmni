set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"
DATA_ROOT="${DATA_ROOT:-./data}"
OUTPUT_PATH="${OUTPUT_PATH:-./checkpoints/cityomni_stage1.pt}"
METRICS_PATH="${METRICS_PATH:-./outputs/stage1_metrics.json}"

export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

"${PYTHON_BIN}" -m cityomni.train.stage1_align \
  --model-path "${MODEL_PATH}" \
  --data-root "${DATA_ROOT}" \
  --output-path "${OUTPUT_PATH}" \
  --metrics-path "${METRICS_PATH}" \
  --train-ratio 0.6 \
  --val-ratio 0.2 \
  --gap-steps 12 \
  "$@"
