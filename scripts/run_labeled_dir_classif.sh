#!/usr/bin/env bash
# Shared launcher for binary vessel/noise training on mixed-class --data_dir files.
# Usage:
#   DATA_DIR=/path/to/by_day scripts/run_labeled_dir_classif.sh <model.py> <run_name>
#   scripts/run_labeled_dir_classif.sh <model.py> <run_name> /path/to/by_day

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <model_file> <run_name> [data_dir]" >&2
    echo "   or: DATA_DIR=/path/to/by_day $0 <model_file> <run_name>" >&2
    exit 1
fi

MODEL_FILE="$1"
RUN_NAME="$2"
DATA_DIR="${3:-${DATA_DIR:-}}"

if [[ -z "${DATA_DIR}" ]]; then
    echo "Set DATA_DIR or pass it as the third argument." >&2
    exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
    echo "DATA_DIR is not a directory: ${DATA_DIR}" >&2
    exit 1
fi
if [[ ! -f "${MODEL_FILE}" ]]; then
    echo "Model file not found: ${MODEL_FILE}" >&2
    exit 1
fi

mkdir -p results

python src/model_experiment_hdf5.py \
    --use_directory_mode true \
    --data_dir "${DATA_DIR}" \
    --expected_channels 500 \
    --expected_points 100 \
    --model_file "${MODEL_FILE}" \
    --is_NN false \
    --is_regression false \
    --n_seconds 50 \
    --n_overlapping_seconds -10 \
    --average_signals channel \
    --apply_log true \
    --instance_window 5 \
    --use_mid_target true \
    --join_higher_classes true \
    --balance_classes unbalanced \
    --random_state 42 \
    --run_name "${RUN_NAME}" \
    --mlflow_experiment_name DAS-directory-classif \
    --mlflow_tracking_uri sqlite:///mlflow.db
