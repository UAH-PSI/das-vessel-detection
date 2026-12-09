#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${SCRIPT_DIR}/run_labeled_dir_classif.sh" \
    models/baseline_rf_classification_model.py \
    rf-classif-labeled-dir \
    "$@"
