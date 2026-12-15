set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
TASK="${TASK:-flow}"
MODE="${MODE:-in_domain}"
DATA_DIR="${DATA_DIR:-./data/flow/CAD4}"
BUNDLE="${BUNDLE:-./checkpoints/cityomni_unified.pt}"
OUTPUT_JSON="${OUTPUT_JSON:-./outputs/eval_${TASK}.json}"

export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

case "${TASK}" in
  flow)
    "${PYTHON_BIN}" -m cityomni.eval.eval_flow \
      --data-dir "${DATA_DIR}" \
      --mode "${MODE}" \
      --bundle "${BUNDLE}" \
      --output-json "${OUTPUT_JSON}" \
      "$@"
    ;;
  traj)
    "${PYTHON_BIN}" -m cityomni.eval.eval_trajectory \
      --city-dir "${DATA_DIR}" \
      --mode "${MODE}" \
      --bundle "${BUNDLE}" \
      --output-json "${OUTPUT_JSON}" \
      "$@"
    ;;
  poi)
    "${PYTHON_BIN}" -m cityomni.eval.eval_poi \
      --city-dir "${DATA_DIR}" \
      --mode "${MODE}" \
      --bundle "${BUNDLE}" \
      --output-json "${OUTPUT_JSON}" \
      "$@"
    ;;
  backbone)
    MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B-Base}"
    DATA_TYPE="${DATA_TYPE:-flow}"
    "${PYTHON_BIN}" -m cityomni.eval.eval_backbone \
      --model-path "${MODEL_PATH}" \
      --checkpoint "${BUNDLE}" \
      --data-dir "${DATA_DIR}" \
      --data-type "${DATA_TYPE}" \
      --split test \
      --use-instruction \
      --output-json "${OUTPUT_JSON}" \
      "$@"
    ;;
  *)
    echo "Unsupported TASK: ${TASK}" >&2
    exit 1
    ;;
esac
