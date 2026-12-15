set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
TASK="${TASK:-flow}"
MODE="${MODE:-in_domain}"
DATA_DIR="${DATA_DIR:-./data/flow/CAD4}"
SOURCE_DIRS="${SOURCE_DIRS:-}"
TARGET_NAME="${TARGET_NAME:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/heads/${TASK}}"

export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"

case "${TASK}" in
  flow)
    if [ "${MODE}" = "zero_shot" ]; then
      read -r -a SRC_ARR <<< "${SOURCE_DIRS}"
      "${PYTHON_BIN}" -m cityomni.train.train_flow_head \
        --mode zero_shot \
        --source-dirs "${SRC_ARR[@]}" \
        ${TARGET_NAME:+--target-name "${TARGET_NAME}"} \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    else
      "${PYTHON_BIN}" -m cityomni.train.train_flow_head \
        --mode in_domain \
        --dataset-dir "${DATA_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    fi
    ;;
  traj)
    if [ "${MODE}" = "zero_shot" ]; then
      read -r -a SRC_ARR <<< "${SOURCE_DIRS}"
      "${PYTHON_BIN}" -m cityomni.train.train_traj_head \
        --mode zero_shot \
        --source-dirs "${SRC_ARR[@]}" \
        ${TARGET_NAME:+--target-name "${TARGET_NAME}"} \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    else
      "${PYTHON_BIN}" -m cityomni.train.train_traj_head \
        --mode in_domain \
        --city-dir "${DATA_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    fi
    ;;
  poi)
    if [ "${MODE}" = "zero_shot" ]; then
      read -r -a SRC_ARR <<< "${SOURCE_DIRS}"
      "${PYTHON_BIN}" -m cityomni.train.train_poi_head \
        --mode zero_shot \
        --source-dirs "${SRC_ARR[@]}" \
        ${TARGET_NAME:+--target-name "${TARGET_NAME}"} \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    else
      "${PYTHON_BIN}" -m cityomni.train.train_poi_head \
        --mode in_domain \
        --city-dir "${DATA_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        "$@"
    fi
    ;;
  *)
    echo "Unsupported TASK: ${TASK}" >&2
    exit 1
    ;;
esac
