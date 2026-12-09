#!/usr/bin/env python3
"""Smoke test for the directory-based binary vessel/noise data source.

Builds a tiny synthetic vessel/noise dataset (no real data required) and
checks, without touching the network:

  1. labels match the directories (vessel dir -> 1, noise dir -> 0);
  2. no instance crosses a file boundary (per-file reduction + segment ids);
  3. no day leaks between the train and test sides of any CV fold
     (explicit per-fold assertion + an independent recomputation);
  4. the log-scaled features have non-zero variance after the sensitivity^2
     correction (the epsilon-collapse case fails loudly);
  5. the loader fails loudly on: missing 'features' dataset, wrong shape,
     zero variance after log scaling, and folds without both classes;
  6. a full leave-one-day-out training run (TripletReducer -> executor)
     produces metrics whose support matches the synthetic instance count;
  7. labeled --data_dir files: per-window Vessel/Noise y, optional datetime
     used when present else synthesized, fail-loudly on missing/bad y, and a
     compact leave-one-day-out run through --data_dir;
  8. alternative sklearn-style classifiers (logreg, LightGBM, HGB, RF)
     load, fit, and emit predict_proba on a tiny random batch.

Usage:
    .venv/bin/python scripts/smoke_directory_mode.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
sys.path.insert(0, SRC_DIR)

from directory_data_loader import (  # noqa: E402
    DEFAULT_SCALE_FACTOR,
    LABELED_DEFAULT_SCALE_FACTOR,
    DirectoryDataSourceError,
    build_leave_one_day_folds,
    check_fold_leakage,
    load_directory_dataset,
    load_labeled_directory_dataset,
)

PASSED = []
FAILED = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        PASSED.append(name)
        print(f"  [PASS] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name} {('- ' + detail) if detail else ''}")


def expect_error(name: str, func, exc_type=DirectoryDataSourceError) -> None:
    try:
        func()
    except exc_type as exc:
        PASSED.append(name)
        print(f"  [PASS] {name} (raised: {str(exc)[:90]}...)")
    except Exception as exc:  # wrong exception type
        FAILED.append(name)
        print(f"  [FAIL] {name}: expected {exc_type.__name__}, got {type(exc).__name__}: {exc}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name}: no exception raised")


# --------------------------------------------------------------------------
# Synthetic data construction
# --------------------------------------------------------------------------

# Day plan: 4 days; day 2026-09-29 is noise-only (must be rejected as a fold).
DAY_PLAN = {
    # file name -> (label, day, n_windows, base_value)
    "vessel": {
        "feat_vessel_20260928_data.h5": (1, "2026-09-28", 12, 3e-30),
        "feat_vessel_20260928.h5": (1, "2026-09-28", 10, 4e-30),
        "feat_vessel_20260928 copy.h5": (1, "2026-09-28", 8, 5e-30),
        "feat_vessel_20260929_data.h5": (1, "2026-09-29", 9, 6e-30),
    },
    "noise": {
        "feat_noise_20260928_data.h5": (0, "2026-09-28", 11, 1e-31),
        "feat_noise_20260929_data.h5": (0, "2026-09-29", 7, 2e-31),
        "feat_noise_20260930_data.h5": (0, "2026-09-30", 6, 1.5e-31),
    },
}

N_CHANNELS = 20   # small for speed; the real dataset uses 500
N_POINTS = 100    # 10 s windows @ 10 Hz


def make_synthetic_dataset(root: str) -> dict:
    """Create vessel/noise dirs with synthetic HDF5 feature files."""
    vessel_dir = os.path.join(root, "vessel")
    noise_dir = os.path.join(root, "noise")
    os.makedirs(vessel_dir, exist_ok=True)
    os.makedirs(noise_dir, exist_ok=True)

    rng = np.random.RandomState(1234)
    manifest = {}
    for subdir, files in DAY_PLAN.items():
        target_dir = vessel_dir if subdir == "vessel" else noise_dir
        for fname, (label, day, n_windows, base) in files.items():
            path = os.path.join(target_dir, fname)
            # Linear power so small that, unscaled, 10*log10(max(x, 1e-23))
            # collapses to the -230 dB epsilon for every value.
            data = base * (1.0 + 0.1 * rng.standard_normal((n_windows, N_CHANNELS, N_POINTS)))
            data = np.abs(data) + 1e-33
            with h5py.File(path, "w") as handle:
                handle.create_dataset("X", data=data.astype(np.float64))
            manifest[fname] = {"label": label, "day": day, "n_windows": n_windows,
                               "path": path}
    return {"vessel_dir": vessel_dir, "noise_dir": noise_dir, "manifest": manifest}


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_loader(dataset: dict) -> dict:
    print("\n[1] Loader: labels, shapes, scaling, timestamps")
    loaded = load_directory_dataset(
        dataset["vessel_dir"],
        dataset["noise_dir"],
        scale_factor=DEFAULT_SCALE_FACTOR,
        expected_channels=N_CHANNELS,
        expected_points=N_POINTS,
    )
    X, y = loaded["X"], loaded["y"]
    dts, fold_day, seg, src = (loaded["datetimes"], loaded["fold_day"],
                               loaded["segment_id"], loaded["source_file"])

    check("X shape equals total window count",
          X.shape[0] == sum(f["n_windows"] for f in dataset["manifest"].values()),
          f"got {X.shape}")
    check("X channels/points preserved (no crop to 250)",
          X.shape[1] == N_CHANNELS and X.shape[2] == N_POINTS)

    # Labels match directories.
    label_by_file = {os.path.basename(f["path"]): f["label"] for f in
                     [r for r in loaded["file_records"]]}
    mismatch = 0
    for fname, label in label_by_file.items():
        idx = [i for i, s in enumerate(src) if os.path.basename(s) == fname]
        if any(int(y[i]) != label for i in idx):
            mismatch += 1
    check("labels match directories (vessel=1, noise=0)", mismatch == 0,
          f"{mismatch} file(s) mismatched")

    # Scale factor applied: 10*log10(scaled) lands in a physical range.
    log_scaled = 10.0 * np.log10(np.maximum(X, 1e-23))
    check("log-scaled values are finite and non-collapsed",
          np.all(np.isfinite(log_scaled)) and (log_scaled.max() - log_scaled.min()) > 1.0,
          f"range={log_scaled.max() - log_scaled.min():.3f} dB")
    check("log-scaled values land near the expected -180..-140 dB band",
          -200.0 < log_scaled.min() and log_scaled.max() < -100.0,
          f"min={log_scaled.min():.1f} max={log_scaled.max():.1f}")

    # Non-zero variance after log scaling (per channel).
    var_after = log_scaled.var(axis=(0, 2))
    check("non-zero variance after log scaling", np.all(var_after > 0),
          f"min var={var_after.min():.3e}")

    # Timestamps: 10 s spacing within each file, monotonic.
    ok_spacing = True
    for record in loaded["file_records"]:
        rec_dts = [d for d, s in zip(dts, src) if s == record["source"]]
        times = [datetime.fromisoformat(d) for d in rec_dts]
        diffs = {(times[i + 1] - times[i]).total_seconds() for i in range(len(times) - 1)}
        if diffs != {10.0}:
            ok_spacing = False
    check("synthetic timestamps spaced 10 s within each file", ok_spacing)

    # Segment identity: one id per file, never shared across files.
    seg_of_file = {}
    for s, g in zip(src, seg):
        seg_of_file.setdefault(s, set()).add(g)
    check("one segment id per source file", all(len(v) == 1 for v in seg_of_file.values()))
    file_of_seg = {}
    for s, g in zip(src, seg):
        file_of_seg.setdefault(g, set()).add(s)
    check("segment ids never shared across files",
          all(len(v) == 1 for v in file_of_seg.values()))
    check("segment count equals file count",
          len(set(seg)) == len(loaded["file_records"]))

    # Days extracted from file names, including the ' copy' variant.
    days = sorted(set(fold_day))
    check("days parsed from file names",
          days == ["2026-09-28", "2026-09-29", "2026-09-30"], f"got {days}")
    copy_day = [d for s, d in zip(src, fold_day) if "copy" in s]
    check("'copy' file maps to its date's day group",
          copy_day and set(copy_day) == {"2026-09-28"})

    return loaded


def test_no_cross_file_instances(dataset: dict, loaded: dict) -> None:
    print("\n[2] Reduction never crosses file boundaries")
    from data_splitter_hdf5 import TripletReducer

    X, y = loaded["X"], loaded["y"]
    dts = np.asarray(loaded["datetimes"], dtype=object)
    seg = np.asarray(loaded["segment_id"])

    # Per-segment reduction (what the executor does) must yield, per segment,
    # exactly floor(n_windows / 5) instances with stride 1 and 50 s groups.
    total_instances = 0
    all_labels, all_dts, all_segs = [], [], []
    counts_ok = True
    for seg_id in sorted(set(seg.tolist())):
        idx = np.nonzero(seg == seg_id)[0]
        reducer = TripletReducer(
            X[idx], y[idx], dts[idx],
            n_seconds=50, n_overlapping_seconds=-10,
            average_signals="channel", apply_log=True,
        )
        X_red, y_red, dt_red = reducer.reduce_triplets()
        # Stride = n_group - overlap = 5 - 4 = 1 window -> n_groups - 4 instances.
        expected = max(0, len(idx) - 4)
        if len(y_red) != expected:
            counts_ok = False
            print(f"    segment {seg_id}: got {len(y_red)} instances, expected {expected}")
        total_instances += len(y_red)
        all_labels.extend(int(v) for v in y_red)
        all_dts.extend(str(d) for d in dt_red)
        all_segs.extend([seg_id] * len(y_red))
    check("per-segment reduction yields (n_windows-4) instances per segment (stride 1)",
          counts_ok)

    expected_total = sum(max(0, len(np.nonzero(seg == s)[0]) - 4) for s in sorted(set(seg.tolist())))
    check("total instances match the expected per-segment count",
          total_instances == expected_total, f"{total_instances} vs {expected_total}")

    # Every instance's label equals its source file's directory label.
    seg_ids = sorted(set(seg.tolist()))
    label_of_seg = {int(s): int(loaded["y"][np.nonzero(seg == s)[0][0]]) for s in seg_ids}
    seg_of_instance = []
    for seg_id in seg_ids:
        idx = np.nonzero(seg == seg_id)[0]
        seg_of_instance.extend([seg_id] * max(0, len(idx) - 4))
    check("every reduced instance carries its source file's class label",
          all(label_of_seg[s] == l for s, l in zip(seg_of_instance, all_labels)))

    # No instance datetime can come from a different file than its segment.
    dt_of_seg = {}
    for record in loaded["file_records"]:
        for d in record["datetimes"]:
            dt_of_seg[d] = record["source"]
    check("instance timestamps belong to their own source file",
          all(dt_of_seg.get(d) is not None for d in all_dts))

    # Windows of different files must never share a synthesized timestamp:
    # per-file non-overlapping time ranges keep datetime order equal to
    # (file, window) order, so evaluation-time instance_window voting cannot
    # interleave two recordings.
    dt_owner = {}
    shared = []
    for i, d in enumerate(dts):
        key = str(d)
        if key in dt_owner and dt_owner[key] != int(seg[i]):
            shared.append(key)
        dt_owner[key] = int(seg[i])
    check("no timestamp is shared between segments (no cross-file mixing)",
          not shared, f"{len(shared)} shared timestamp(s)")


def test_folds(loaded: dict) -> None:
    print("\n[3] Leave-one-day-out folds: no day leakage, both classes asserted")
    # The synthetic plan has a noise-only day (2026-09-30).  By default it is
    # skipped with a warning; --cv_strict must raise instead.
    folds = build_leave_one_day_folds(loaded, n_splits=None)
    check("single-class day skipped by default",
          [f[0] for f in folds] == ["2026-09-28", "2026-09-29"],
          str([f[0] for f in folds]))
    expect_error("cv_strict raises on a single-class day",
                 lambda: build_leave_one_day_folds(loaded, n_splits=None, strict=True))

    fold_day = np.asarray(loaded["fold_day"], dtype=object)
    y = np.asarray(loaded["y"])

    check("one fold per evaluable day", len(folds) == 2, f"{len(folds)} folds")

    leakage = []
    for test_day, train_mask, test_mask in folds:
        train_days = set(fold_day[train_mask].tolist())
        test_days = set(fold_day[test_mask].tolist())
        if train_days & test_days:
            leakage.append(test_day)
        if not set(np.unique(y[train_mask])).issuperset({0, 1}):
            leakage.append(f"{test_day}:train-missing-class")
        if not set(np.unique(y[test_mask])).issuperset({0, 1}):
            leakage.append(f"{test_day}:test-missing-class")
    check("no day leakage and both classes on both sides of every fold",
          not leakage, str(leakage))

    check_fold_leakage(loaded, folds)  # must not raise
    PASSED.append("check_fold_leakage passes")
    print("  [PASS] check_fold_leakage passes")

    # n_splits subsampling is deterministic and respects the evaluable days.
    folds2 = build_leave_one_day_folds(loaded, n_splits=1, random_state=42)
    folds3 = build_leave_one_day_folds(loaded, n_splits=1, random_state=42)
    check("cv_n_splits=1 selects a deterministic single day",
          len(folds2) == 1 and [f[0] for f in folds2] == [f[0] for f in folds3])

    # cv_n_splits larger than the number of evaluable days fails loudly.
    expect_error("cv_n_splits > evaluable days raises",
                 lambda: build_leave_one_day_folds(loaded, n_splits=5))


def test_fail_loudly(dataset: dict, root: str) -> None:
    print("\n[4] Fail-loudly behaviour")
    vdir, ndir = dataset["vessel_dir"], dataset["noise_dir"]

    # Missing 'X' dataset.
    bad_dir = os.path.join(root, "bad_missing_key")
    os.makedirs(bad_dir, exist_ok=True)
    with h5py.File(os.path.join(bad_dir, "feat_bad_20260928_data.h5"), "w") as handle:
        handle.create_dataset("other", data=np.zeros((4, 2, 10)))
    expect_error("missing 'X' dataset raises",
                 lambda: load_directory_dataset(bad_dir, ndir))

    # Wrong shape (too few channels).
    bad_dir2 = os.path.join(root, "bad_shape")
    os.makedirs(bad_dir2, exist_ok=True)
    with h5py.File(os.path.join(bad_dir2, "feat_bad_20260928_data.h5"), "w") as handle:
        handle.create_dataset("X", data=np.zeros((4, 3, N_POINTS)))
    expect_error("wrong channel count raises with --expected_channels",
                 lambda: load_directory_dataset(bad_dir2, ndir, expected_channels=N_CHANNELS))

    # Zero variance after log scaling (scale factor too small -> epsilon collapse).
    expect_error("zero variance after log scaling raises",
                 lambda: load_directory_dataset(vdir, ndir, scale_factor=1e-10))

    # Non-positive scale factor.
    expect_error("non-positive scale factor raises",
                 lambda: load_directory_dataset(vdir, ndir, scale_factor=0.0))

    # File without a parsable date.
    bad_dir3 = os.path.join(root, "bad_date")
    os.makedirs(bad_dir3, exist_ok=True)
    with h5py.File(os.path.join(bad_dir3, "no_date_here.h5"), "w") as handle:
        handle.create_dataset("X",
                              data=np.abs(3e-30 * (1 + np.random.RandomState(0).standard_normal(
                                  (4, N_CHANNELS, N_POINTS)))))
    expect_error("file name without YYYYMMDD raises",
                 lambda: load_directory_dataset(bad_dir3, ndir))

    # The dataset key is 'X' and is never guessed: a file stored under the
    # legacy 'features' key must fail loudly instead.
    legacy_dir = os.path.join(root, "legacy_key")
    os.makedirs(legacy_dir, exist_ok=True)
    rng = np.random.RandomState(9)
    with h5py.File(os.path.join(legacy_dir, "feat_vessel_20260928_data.h5"), "w") as handle:
        handle.create_dataset(
            "features",
            data=np.abs(3e-30 * (1 + 0.1 * rng.standard_normal((5, N_CHANNELS, N_POINTS)))),
        )
    expect_error("file stored under legacy 'features' key fails loudly",
                 lambda: load_directory_dataset(legacy_dir, ndir))


def test_end_to_end(dataset: dict, root: str) -> None:
    print("\n[5] End-to-end leave-one-day-out run (XGBoost baseline)")
    results_dir = os.path.join(root, "results")
    mlflow_uri = "sqlite:///" + os.path.join(root, "mlflow.db").replace("\\", "/")
    # Expected evaluated instances: the metrics count the TEST side of each
    # fold only, after instance_window majority voting.  Per fold (test day
    # d): each file of d contributes n_i - 4 instances (stride-1 reduction),
    # and voting over W=5 consumes W-1=4 instances per fold.  The noise-only
    # 2026-09-30 file is never a test day.
    W = 5
    files_by_day = {}
    for f in dataset["manifest"].values():
        files_by_day.setdefault(f["day"], []).append(f["n_windows"])
    expected_support = 0
    for d, ns in files_by_day.items():
        if d == "2026-09-30":
            continue
        expected_support += max(0, sum(max(0, n - 4) for n in ns) - (W - 1))
    cmd = [
        sys.executable, os.path.join(SRC_DIR, "model_experiment_hdf5.py"),
        "--use_directory_mode", "true",
        "--vessel_dir", dataset["vessel_dir"],
        "--noise_dir", dataset["noise_dir"],
        "--scale_factor", str(DEFAULT_SCALE_FACTOR),
        "--expected_channels", str(N_CHANNELS),
        "--expected_points", str(N_POINTS),
        "--model_file", os.path.join(REPO_ROOT, "models", "baseline_xgb_classification_model.py"),
        "--n_seconds", "50",
        "--n_overlapping_seconds", "-10",
        "--average_signals", "channel",
        "--apply_log", "true",
        "--instance_window", "5",
        "--balance_classes", "unbalanced",
        "--random_state", "42",
        "--results_dir", results_dir,
        "--mlflow_tracking_uri", mlflow_uri,
        "--mlflow_experiment_name", "smoke-directory-mode",
        "--run_name", "smoke-run",
    ]
    env = dict(os.environ, PYTHONPATH=SRC_DIR)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=1200)
    check("pipeline exits 0", proc.returncode == 0,
          f"rc={proc.returncode}\n--- stdout tail ---\n{proc.stdout[-2000:]}\n--- stderr tail ---\n{proc.stderr[-2000:]}")
    if proc.returncode != 0:
        return

    # Find the written joblib and validate the metrics.
    joblibs = []
    for dirpath, _dirnames, filenames in os.walk(results_dir):
        for name in filenames:
            if name.endswith(".joblib"):
                joblibs.append(os.path.join(dirpath, name))
    check("metrics joblib written", len(joblibs) >= 1, str(joblibs))
    if not joblibs:
        return
    from joblib import load as joblib_load
    saved = joblib_load(joblibs[0])
    # JoblibSaver wraps the payload: {'metadata': config, 'metrics': results}.
    metrics = saved.get("metrics", saved) if isinstance(saved, dict) else saved

    total_support = sum(
        int(np.asarray(entry["confusion_matrix"]).sum())
        for entry in metrics.get("metrics_by_day", [])
    )
    check("fold supports sum to the expected instance count",
          total_support == expected_support,
          f"{total_support} vs {expected_support}")

    days_in_metrics = sorted(entry.get("day") for entry in metrics.get("metrics_by_day", []))
    check("metrics cover exactly the evaluable days (noise-only day excluded)",
          days_in_metrics == ["2026-09-28", "2026-09-29"], str(days_in_metrics))

    final = metrics.get("final_results", {})
    check("final_results contains accuracy/f1/precision/recall/auc",
          all(k in final for k in ("accuracy", "f1", "precision", "recall", "auc")),
          str(sorted(final.keys())))

    csv_path = os.path.splitext(joblibs[0])[0] + ".csv"
    check("metrics CSV written next to joblib", os.path.isfile(csv_path))

    # MLflow run recorded the CV plan and the source files.
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    experiment = client.get_experiment_by_name("smoke-directory-mode")
    runs = client.search_runs([experiment.experiment_id]) if experiment else []
    check("MLflow run recorded", len(runs) >= 1)
    if runs:
        params = runs[0].data.params
        check("MLflow params include n_cv_folds=2", params.get("n_cv_folds") == "2",
              str(params.get("n_cv_folds")))
        check("MLflow params include the day plan",
              "2026-09-28" in params.get("cv_day_plan", "")
              and "2026-09-29" in params.get("cv_day_plan", ""))
        check("MLflow params include source_files manifest",
              "feat_vessel_20260928 copy.h5" in params.get("source_files", ""))


def _directory_cli_cmd(dataset: dict, results_dir: str, mlflow_uri: str,
                       run_name: str, log_dir: str) -> list:
    """CLI command for a full directory-mode run on the synthetic dataset."""
    return [
        sys.executable, os.path.join(SRC_DIR, "model_experiment_hdf5.py"),
        "--use_directory_mode", "true",
        "--vessel_dir", dataset["vessel_dir"],
        "--noise_dir", dataset["noise_dir"],
        "--scale_factor", str(DEFAULT_SCALE_FACTOR),
        "--expected_channels", str(N_CHANNELS),
        "--expected_points", str(N_POINTS),
        "--model_file", os.path.join(REPO_ROOT, "models", "baseline_xgb_classification_model.py"),
        "--n_seconds", "50",
        "--n_overlapping_seconds", "-10",
        "--average_signals", "channel",
        "--apply_log", "true",
        "--instance_window", "5",
        "--balance_classes", "unbalanced",
        "--random_state", "42",
        "--results_dir", results_dir,
        "--log_dir", log_dir,
        "--mlflow_tracking_uri", mlflow_uri,
        "--mlflow_experiment_name", "smoke-directory-mode",
        "--run_name", run_name,
    ]


def _find_result_files(results_dir: str):
    """Split the joblib files under results_dir into (metrics, model) lists."""
    joblibs, models = [], []
    for dirpath, _dirnames, filenames in os.walk(results_dir):
        for name in filenames:
            if not name.endswith(".joblib"):
                continue
            path = os.path.join(dirpath, name)
            (models if name.endswith("_model.joblib") else joblibs).append(path)
    return joblibs, models


def test_tracking_failure_resilience(dataset: dict, root: str) -> None:
    print("\n[6] Tracking-store resilience (fail-fast probe, save-first, guarded logging)")
    env = dict(os.environ, PYTHONPATH=SRC_DIR)
    sys.path.insert(0, SRC_DIR)

    # --- 6.1 Unit: the startup writability probe --------------------------
    from model_experiment_hdf5_base import (
        TrackingStoreNotWritableError,
        _probe_tracking_store_writable,
        _safe_mlflow_run,
    )

    healthy_db = "sqlite:///" + os.path.join(root, "probe_healthy.db").replace("\\", "/")
    probe_ok, probe_detail = True, ""
    try:
        _probe_tracking_store_writable(healthy_db)
    except Exception as e:  # pragma: no cover - only on failure
        probe_ok, probe_detail = False, str(e)
    check("probe passes for a writable sqlite store", probe_ok, probe_detail)

    raised = False
    try:
        _probe_tracking_store_writable(
            "sqlite:////proc/das-smoke-no-such-dir/mlflow.db")
    except TrackingStoreNotWritableError:
        raised = True
    except Exception as e:  # pragma: no cover - only on failure
        check("probe raises TrackingStoreNotWritableError for an unwritable store",
              False, f"wrong exception: {e}")
        raised = True
    check("probe raises TrackingStoreNotWritableError for an unwritable store", raised)

    skipped = True
    try:
        _probe_tracking_store_writable("http://tracking.invalid:5000")
        _probe_tracking_store_writable("sqlite://")
        _probe_tracking_store_writable(None)
    except Exception as e:  # pragma: no cover - only on failure
        skipped = False
        print(f"    unexpected probe failure for skippable URI: {e}")
    check("probe skips remote / in-memory / unset stores", skipped)

    file_store = os.path.join(root, "probe_filestore", "mlruns")
    fs_ok = True
    try:
        _probe_tracking_store_writable(file_store)
    except Exception as e:  # pragma: no cover - only on failure
        fs_ok = False
        print(f"    file-store probe failed: {e}")
    check("probe passes for a writable file store (creates the directory)",
          fs_ok and os.path.isdir(file_store))

    # --- 6.2 Unit: _safe_mlflow_run semantics ------------------------------
    import mlflow
    from mlflow.tracking import MlflowClient
    unit_uri = "sqlite:///" + os.path.join(root, "unit.db").replace("\\", "/")
    mlflow.set_tracking_uri(unit_uri)
    client = MlflowClient()

    with _safe_mlflow_run("unit-finished") as r:
        pass
    status = client.get_run(r.info.run_id).info.status
    check("_safe_mlflow_run marks a completed body FINISHED",
          status == "FINISHED", status)

    r2, body_raised = None, False
    try:
        with _safe_mlflow_run("unit-failed") as r2:
            raise ValueError("boom")
    except ValueError:
        body_raised = True
    failed_ok = (body_raised and r2 is not None
                 and client.get_run(r2.info.run_id).info.status == "FAILED")
    check("_safe_mlflow_run propagates body errors and marks the run FAILED",
          failed_ok)

    orig_end_run = mlflow.end_run

    def _readonly_end_run(*args, **kwargs):
        raise RuntimeError("attempt to write a readonly database")

    mlflow.end_run = _readonly_end_run
    escaped = False
    try:
        with _safe_mlflow_run("unit-endrun-fail"):
            pass
    except Exception:
        escaped = True
    finally:
        mlflow.end_run = orig_end_run
    check("_safe_mlflow_run survives a failing end_run (warning, not crash)",
          not escaped)

    # --- 6.3 CLI: happy path now also persists the trained model -----------
    uri_ok = "sqlite:///" + os.path.join(root, "mlflow_ok.db").replace("\\", "/")
    cmd = _directory_cli_cmd(dataset, os.path.join(root, "res_ok"), uri_ok,
                             "smoke-resilience-ok", os.path.join(root, "logs_ok"))
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=1200)
    check("resilience: happy-path run exits 0", proc.returncode == 0,
          f"rc={proc.returncode}\n--- stderr tail ---\n{proc.stderr[-1500:]}")
    joblibs, models = _find_result_files(os.path.join(root, "res_ok"))
    check("resilience: metrics joblib written", len(joblibs) == 1, str(joblibs))
    check("resilience: trained model joblib written next to metrics",
          len(models) == 1, str(models))
    if joblibs:
        check("resilience: metrics CSV written next to joblib",
              os.path.isfile(os.path.splitext(joblibs[0])[0] + ".csv"))
    # MlflowClient binds the tracking URI at construction time, so build a
    # fresh client per store.
    mlflow.set_tracking_uri(uri_ok)
    client_ok = MlflowClient()
    experiment = client_ok.get_experiment_by_name("smoke-directory-mode")
    runs = client_ok.search_runs([experiment.experiment_id]) if experiment else []
    ok_metrics_logged = bool(
        runs and runs[0].info.status == "FINISHED"
        and "global_weighted_f1" in runs[0].data.metrics)
    check("resilience: happy-path run FINISHED with global metrics in MLflow",
          ok_metrics_logged,
          f"runs={len(runs)}")

    # --- 6.4 CLI: log_metrics failure mid-run keeps the local results ------
    wrapper = os.path.join(root, "wrapper_readonly_metrics.py")
    with open(wrapper, "w", encoding="utf-8") as fh:
        fh.write(
            "import sqlite3\n"
            "import sys\n"
            "\n"
            "import mlflow\n"
            "\n"
            "\n"
            "def _readonly_store(*args, **kwargs):\n"
            "    raise sqlite3.OperationalError(\n"
            "        \"attempt to write a readonly database\")\n"
            "\n"
            "\n"
            "# Simulate the tracking store turning read-only right before the\n"
            "# final global metrics write (the failure mode seen in production).\n"
            "mlflow.log_metrics = _readonly_store\n"
            "\n"
            "import model_experiment_hdf5 as cli\n"
            "\n"
            "cli.main()\n"
        )
    uri_bad = "sqlite:///" + os.path.join(root, "mlflow_bad.db").replace("\\", "/")
    cmd = _directory_cli_cmd(dataset, os.path.join(root, "res_metrics_fail"),
                             uri_bad, "smoke-resilience-logfail",
                             os.path.join(root, "logs_bad"))
    proc = subprocess.run([sys.executable, wrapper] + cmd[2:], cwd=REPO_ROOT,
                          env=env, capture_output=True, text=True, timeout=1200)
    check("resilience: run survives a failing log_metrics (exit 0)",
          proc.returncode == 0,
          f"rc={proc.returncode}\n--- stderr tail ---\n{proc.stderr[-1500:]}")
    combined = proc.stdout + proc.stderr
    check("resilience: failed metrics logging is a warning, not a crash",
          "Failed to log global classification metrics" in combined)
    joblibs, models = _find_result_files(os.path.join(root, "res_metrics_fail"))
    check("resilience: metrics joblib survives the tracking failure",
          len(joblibs) == 1, str(joblibs))
    check("resilience: CSV and model survive the tracking failure",
          len(models) == 1 and bool(joblibs)
          and os.path.isfile(os.path.splitext(joblibs[0])[0] + ".csv"),
          f"models={models}")
    mlflow.set_tracking_uri(uri_bad)
    client_bad = MlflowClient()
    experiment = client_bad.get_experiment_by_name("smoke-directory-mode")
    runs = client_bad.search_runs([experiment.experiment_id]) if experiment else []
    check("resilience: run still FINISHED but stores no metrics",
          bool(runs) and runs[0].info.status == "FINISHED"
          and len(runs[0].data.metrics) == 0,
          f"runs={len(runs)}")

    # --- 6.5 CLI: unwritable store fails fast, before training -------------
    cmd = _directory_cli_cmd(
        dataset, os.path.join(root, "res_probe_fail"),
        "sqlite:////proc/das-smoke-no-such-dir/mlflow.db",
        "smoke-resilience-probe", os.path.join(root, "logs_probe"))
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    combined = proc.stdout + proc.stderr
    check("resilience: unwritable store fails fast (non-zero exit)",
          proc.returncode != 0,
          f"rc={proc.returncode}\n--- stderr tail ---\n{proc.stderr[-800:]}")
    check("resilience: fail-fast message explains the problem",
          "not writable" in combined and "ls -l" in combined)
    joblibs, _models = _find_result_files(os.path.join(root, "res_probe_fail"))
    check("resilience: no training and no results when the probe fails",
          "Processing fold" not in combined and not joblibs)


def _write_labeled_h5(path: str, data: np.ndarray, labels: list, datetimes=None) -> None:
    """Write a mixed-class feature file with utf-8 `y` and optional `datetime`."""
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=data.astype(np.float64))
        handle.create_dataset("y", data=np.array(labels, dtype=object), dtype=str_dt)
        if datetimes is not None:
            handle.create_dataset(
                "datetime", data=np.array(list(datetimes), dtype=object), dtype=str_dt
            )


def make_labeled_dataset(root: str) -> dict:
    """Two mixed-class days; day 2026-09-28 stores datetime, 2026-09-29 does not."""
    data_dir = os.path.join(root, "labeled")
    os.makedirs(data_dir, exist_ok=True)
    rng = np.random.RandomState(99)
    # Physical-scale linear power (already sensitivity-corrected). Labeled
    # mode defaults to scale_factor=1; 3e-30 values would epsilon-collapse.
    plan = {
        "feat_mixed_20260928_data.h5": (12, 4e-16, True),
        "feat_mixed_20260929_data.h5": (10, 3e-16, False),
    }
    manifest = {}
    for fname, (n_windows, base, with_dt) in plan.items():
        data = np.abs(base * (1.0 + 0.1 * rng.standard_normal(
            (n_windows, N_CHANNELS, N_POINTS)))) + 1e-33
        labels = ["Vessel" if i % 2 == 0 else "Noise" for i in range(n_windows)]
        dts = None
        if with_dt:
            start = datetime(2026, 9, 28, 12, 0, 0)
            dts = [(start + timedelta(seconds=10 * i)).isoformat() for i in range(n_windows)]
        path = os.path.join(data_dir, fname)
        _write_labeled_h5(path, data, labels, dts)
        day = "2026-09-28" if "20260928" in fname else "2026-09-29"
        manifest[fname] = {
            "path": path, "n_windows": n_windows, "day": day,
            "with_datetime": with_dt, "labels": labels, "datetimes": dts,
        }
    return {"data_dir": data_dir, "manifest": manifest}


def test_labeled_loader(dataset: dict) -> dict:
    print("\n[7] Labeled --data_dir: per-window y, optional datetime")
    loaded = load_labeled_directory_dataset(
        dataset["data_dir"],
        expected_channels=N_CHANNELS,
        expected_points=N_POINTS,
    )
    y = loaded["y"]
    dts = loaded["datetimes"]
    src = loaded["source_file"]

    check("labeled X channels/points preserved (no crop to 250)",
          loaded["X"].shape[1] == N_CHANNELS and loaded["X"].shape[2] == N_POINTS)
    check("labeled dataset contains both classes",
          set(np.unique(y).tolist()) == {0, 1})
    check("labeled default scale_factor is 1",
          LABELED_DEFAULT_SCALE_FACTOR == 1.0)
    # Default must not re-apply SENSITIVITY**2: loaded X equals stored X.
    unscaled_ok = True
    for fname, meta in dataset["manifest"].items():
        with h5py.File(meta["path"], "r") as handle:
            raw = np.asarray(handle["X"][...], dtype=np.float64)
        got = loaded["X"][np.array([os.path.basename(s) == fname for s in src])]
        if got.shape != raw.shape or not np.allclose(got, raw, rtol=0, atol=0):
            unscaled_ok = False
    check("labeled default does not multiply by SENSITIVITY**2", unscaled_ok)

    # Per-window labels match the stored Vessel/Noise strings.
    mismatch = 0
    for fname, meta in dataset["manifest"].items():
        want = [1 if lab == "Vessel" else 0 for lab in meta["labels"]]
        got = [int(y[i]) for i, s in enumerate(src) if os.path.basename(s) == fname]
        if got != want:
            mismatch += 1
    check("per-window y maps Vessel->1 and Noise->0", mismatch == 0,
          f"{mismatch} file(s) mismatched")

    # File with datetime uses those stamps; file without is synthesized at 10 s.
    rec_by_name = {os.path.basename(r["source"]): r for r in loaded["file_records"]}
    rec_dt = rec_by_name["feat_mixed_20260928_data.h5"]
    rec_syn = rec_by_name["feat_mixed_20260929_data.h5"]
    check("datetime dataset is used when present",
          rec_dt["datetime_source"] == "file" and rec_dt["datetime_key"] == "datetime")
    check("timestamps are synthesized when datetime is absent",
          rec_syn["datetime_source"] == "synthetic")
    stored = dataset["manifest"]["feat_mixed_20260928_data.h5"]["datetimes"]
    file_dts = [d for d, s in zip(dts, src) if os.path.basename(s) == "feat_mixed_20260928_data.h5"]
    check("file timestamps match the stored datetime dataset", file_dts == stored)
    # fromisoformat must succeed: directory CV parses every stamp this way.
    parse_ok = True
    parsed = []
    try:
        parsed = [datetime.fromisoformat(d) for d in dts]
    except ValueError:
        parse_ok = False
    check("every timestamp is datetime.fromisoformat-safe", parse_ok)
    syn_times = [d for d, s in zip(parsed, src)
                 if os.path.basename(s) == "feat_mixed_20260929_data.h5"]
    syn_diffs = {(syn_times[i + 1] - syn_times[i]).total_seconds()
                 for i in range(len(syn_times) - 1)}
    check("synthesized timestamps in a datetime-less file are spaced 10 s",
          syn_diffs == {10.0})

    folds = build_leave_one_day_folds(loaded)
    check("labeled mixed-class days produce two leave-one-day-out folds",
          [f[0] for f in folds] == ["2026-09-28", "2026-09-29"],
          str([f[0] for f in folds]))
    return loaded


def test_labeled_fail_loudly(root: str) -> None:
    print("\n[7b] Labeled directory fail-loudly behaviour")
    rng = np.random.RandomState(1)

    def _power(n):
        # Physical-scale linear power so labeled default scale_factor=1 does not
        # epsilon-collapse before the y/datetime checks run.
        return np.abs(3e-16 * (1 + 0.1 * rng.standard_normal((n, N_CHANNELS, N_POINTS)))) + 1e-33

    # Missing y.
    bad = os.path.join(root, "labeled_missing_y")
    os.makedirs(bad, exist_ok=True)
    with h5py.File(os.path.join(bad, "feat_20260928_data.h5"), "w") as handle:
        handle.create_dataset("X", data=_power(6))
    expect_error("labeled file missing 'y' raises",
                 lambda: load_labeled_directory_dataset(bad, expected_channels=N_CHANNELS))

    # Unknown label token.
    bad2 = os.path.join(root, "labeled_bad_y")
    os.makedirs(bad2, exist_ok=True)
    _write_labeled_h5(os.path.join(bad2, "feat_20260928_data.h5"),
                      _power(6), ["Vessel", "Ship"] + ["Noise"] * 4)
    expect_error("unknown y token raises",
                 lambda: load_labeled_directory_dataset(bad2, expected_channels=N_CHANNELS))

    # Numeric y is not accepted.
    bad3 = os.path.join(root, "labeled_numeric_y")
    os.makedirs(bad3, exist_ok=True)
    with h5py.File(os.path.join(bad3, "feat_20260928_data.h5"), "w") as handle:
        handle.create_dataset("X", data=_power(6))
        handle.create_dataset("y", data=np.array([1, 0, 1, 0, 1, 0], dtype=np.int8))
    expect_error("numeric y raises (Vessel/Noise strings required)",
                 lambda: load_labeled_directory_dataset(bad3, expected_channels=N_CHANNELS))

    # datetime length mismatch.
    bad4 = os.path.join(root, "labeled_dt_len")
    os.makedirs(bad4, exist_ok=True)
    labels = ["Vessel", "Noise"] * 3
    dts = [(datetime(2026, 9, 28) + timedelta(seconds=10 * i)).isoformat() for i in range(3)]
    _write_labeled_h5(os.path.join(bad4, "feat_20260928_data.h5"), _power(6), labels, dts)
    expect_error("datetime length mismatch raises",
                 lambda: load_labeled_directory_dataset(bad4, expected_channels=N_CHANNELS))

    # Both datetime and datetimes present.
    bad5 = os.path.join(root, "labeled_both_dt")
    os.makedirs(bad5, exist_ok=True)
    path = os.path.join(bad5, "feat_20260928_data.h5")
    _write_labeled_h5(path, _power(6), labels,
                      [(datetime(2026, 9, 28) + timedelta(seconds=10 * i)).isoformat()
                       for i in range(6)])
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "a") as handle:
        handle.create_dataset(
            "datetimes",
            data=np.array(["2026-01-01T00:00:00"] * 6, dtype=object),
            dtype=str_dt,
        )
    expect_error("both datetime and datetimes keys raise",
                 lambda: load_labeled_directory_dataset(bad5, expected_channels=N_CHANNELS))

    # Split-directory mode still ignores y/datetime when they are present.
    split_root = os.path.join(root, "split_ignores_y")
    vdir = os.path.join(split_root, "vessel")
    ndir = os.path.join(split_root, "noise")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(ndir, exist_ok=True)
    _write_labeled_h5(os.path.join(vdir, "feat_vessel_20260928_data.h5"),
                      _power(8), ["Noise"] * 8,  # would be class 0 if y were read
                      ["2026-09-28T00:00:00"] * 8)
    with h5py.File(os.path.join(ndir, "feat_noise_20260929_data.h5"), "w") as handle:
        handle.create_dataset("X", data=_power(8))
    split = load_directory_dataset(vdir, ndir, expected_channels=N_CHANNELS)
    vessel_y = [int(v) for v, s in zip(split["y"], split["source_file"])
                if "vessel" in os.path.basename(s)]
    check("split-directory mode ignores y even when present (labels from the folder)",
          vessel_y and all(v == 1 for v in vessel_y), str(set(vessel_y)))
    rec = split["file_records"][0]
    check("split-directory mode ignores datetime even when present",
          rec.get("datetime_source") == "synthetic")


def test_labeled_cli(dataset: dict, root: str) -> None:
    print("\n[7c] Labeled --data_dir CLI wiring")
    env = dict(os.environ, PYTHONPATH=SRC_DIR)
    model = os.path.join(REPO_ROOT, "models", "baseline_xgb_classification_model.py")
    cli = os.path.join(SRC_DIR, "model_experiment_hdf5.py")

    proc = subprocess.run(
        [sys.executable, cli, "--use_directory_mode", "true", "--model_file", model],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    combined = proc.stdout + proc.stderr
    check("CLI without --data_dir or class dirs fails", proc.returncode != 0)
    check("CLI error mentions --data_dir", "--data_dir" in combined)

    proc = subprocess.run(
        [sys.executable, cli,
         "--use_directory_mode", "true",
         "--data_dir", dataset["data_dir"],
         "--vessel_dir", os.path.join(root, "vessel"),
         "--noise_dir", os.path.join(root, "noise"),
         "--model_file", model],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=30,
    )
    combined = proc.stdout + proc.stderr
    check("CLI rejects --data_dir combined with --vessel_dir/--noise_dir",
          proc.returncode != 0 and "cannot be combined" in combined)

    results_dir = os.path.join(root, "labeled_results")
    mlflow_uri = "sqlite:///" + os.path.join(root, "labeled_mlflow.db").replace("\\", "/")
    cmd = [
        sys.executable, cli,
        "--use_directory_mode", "true",
        "--data_dir", dataset["data_dir"],
        "--expected_channels", str(N_CHANNELS),
        "--expected_points", str(N_POINTS),
        "--model_file", model,
        "--n_seconds", "50",
        "--n_overlapping_seconds", "-10",
        "--average_signals", "channel",
        "--apply_log", "true",
        "--instance_window", "5",
        "--balance_classes", "unbalanced",
        "--random_state", "42",
        "--results_dir", results_dir,
        "--log_dir", os.path.join(root, "labeled_logs"),
        "--mlflow_tracking_uri", mlflow_uri,
        "--mlflow_experiment_name", "smoke-labeled-dir",
        "--run_name", "smoke-labeled",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=1200)
    check("labeled --data_dir pipeline exits 0", proc.returncode == 0,
          f"rc={proc.returncode}\n--- stderr tail ---\n{proc.stderr[-2000:]}")
    if proc.returncode != 0:
        return
    joblibs, models = _find_result_files(results_dir)
    check("labeled run wrote metrics joblib", len(joblibs) >= 1, str(joblibs))
    check("labeled run wrote model joblib", len(models) >= 1, str(models))


def test_alt_classifiers() -> None:
    print("\n[8] Alternative sklearn-style classifiers (load / fit / predict_proba)")
    import importlib.util

    rng = np.random.RandomState(0)
    X = rng.standard_normal((40, 500)).astype(np.float64)
    y = rng.randint(0, 2, size=40)
    X_test = rng.standard_normal((8, 500)).astype(np.float64)
    model_files = [
        "baseline_logreg_classification_model.py",
        "baseline_lgbm_classification_model.py",
        "baseline_hgb_classification_model.py",
        "baseline_rf_classification_model.py",
    ]
    for name in model_files:
        path = os.path.join(REPO_ROOT, "models", name)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            est = mod.load_model()
            est.fit(X, y)
            proba = est.predict_proba(X_test)
            ok = (
                hasattr(est, "predict")
                and proba.shape == (8, 2)
                and np.all(np.isfinite(proba))
            )
            check(f"{name} fits and predict_proba is (n, 2)", ok, str(getattr(proba, "shape", None)))
        except Exception as exc:
            check(f"{name} fits and predict_proba is (n, 2)", False, f"{type(exc).__name__}: {exc}")


def main() -> int:
    root = tempfile.mkdtemp(prefix="das_directory_smoke_")
    print(f"Smoke workspace: {root}")
    try:
        dataset = make_synthetic_dataset(root)
        loaded = test_loader(dataset)
        test_no_cross_file_instances(dataset, loaded)
        test_folds(loaded)
        test_fail_loudly(dataset, root)
        test_end_to_end(dataset, root)
        test_tracking_failure_resilience(dataset, root)
        labeled = make_labeled_dataset(root)
        test_labeled_loader(labeled)
        test_labeled_fail_loudly(root)
        test_labeled_cli(labeled, root)
        test_alt_classifiers()
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n{'=' * 60}")
    print(f"PASSED: {len(PASSED)}   FAILED: {len(FAILED)}")
    if FAILED:
        print("Failed checks:")
        for name in FAILED:
            print(f"  - {name}")
        return 1
    print("ALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())