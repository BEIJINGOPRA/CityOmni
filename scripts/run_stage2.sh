set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"
DATA_ROOT="${DATA_ROOT:-./data}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-./checkpoints/cityomni_stage1.pt}"
OUTPUT_PATH="${OUTPUT_PATH:-./checkpoints/cityomni_stage2.pt}"
METRICS_PATH="${METRICS_PATH:-./outputs/stage2_metrics.json}"

export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

"${PYTHON_BIN}" -m cityomni.train.stage2_pretrain \
  --model-path "${MODEL_PATH}" \
  --data-root "${DATA_ROOT}" \
  --init-checkpoint "${INIT_CHECKPOINT}" \
  --output-path "${OUTPUT_PATH}" \
  --metrics-path "${METRICS_PATH}" \
  --train-ratio 0.6 \
  --val-ratio 0.2 \
  --gap-steps 12 \
  --grad-checkpoint \
  "$@"
