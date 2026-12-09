#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_labeled_dir_classif.sh" \
    models/baseline_lgbm_classification_model.py \
    lgbm-classif-labeled-dir \
    "$@"
