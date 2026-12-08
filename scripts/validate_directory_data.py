#!/usr/bin/env python3
"""Validate directory-based vessel/noise feature data against the pipeline's assumptions.

Runs the same checks as the synthetic smoke test (labels, sensitivity^2 scaling,
dB range, variance, timestamps, segments, per-file reduction, fold feasibility)
against REAL feature files, and reports every discrepancy between the observed
file structure and the documented layout.

Exit codes:
    0  data valid AND leave-one-day-out folds can be built
    1  hard validation failure (missing dataset, wrong shape, epsilon collapse, ...)
    2  data valid, but folds cannot be built yet (e.g. fewer than two day
       groups, or no day contains both classes)

Usage:
    python scripts/validate_directory_data.py \
        --vessel_dir data/vessel --noise_dir data/noise

    python scripts/validate_directory_data.py --data_dir data/by_day
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import h5py
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from directory_data_loader import (  # noqa: E402
    DATASET_KEY,
    DEFAULT_SCALE_FACTOR,
    LABEL_KEY,
    DirectoryDataSourceError,
    build_leave_one_day_folds,
    find_data_files,
    load_directory_dataset,
    load_labeled_directory_dataset,
)

EPS = 1e-23


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Mixed-class directory (each file has X + y). Mutually exclusive with --vessel_dir/--noise_dir.")
    parser.add_argument("--vessel_dir", type=str, default=None)
    parser.add_argument("--noise_dir", type=str, default=None)
    parser.add_argument("--scale_factor", type=float, default=None,
                        help="LINEAR power multiplier. Default: 1 for --data_dir, SENSITIVITY**2 for vessel/noise dirs.")
    parser.add_argument("--expected_channels", type=int, default=None)
    parser.add_argument("--expected_points", type=int, default=None)
    parser.add_argument("--n_seconds", type=int, default=50)
    parser.add_argument("--n_overlapping_seconds", type=int, default=-10)
    parser.add_argument("--average_signals", type=str, default="channel")
    args = parser.parse_args()

    if args.data_dir and (args.vessel_dir or args.noise_dir):
        parser.error("--data_dir cannot be combined with --vessel_dir/--noise_dir")
    labeled_mode = bool(args.data_dir)
    if not labeled_mode:
        args.vessel_dir = args.vessel_dir or os.path.join("data", "vessel")
        args.noise_dir = args.noise_dir or os.path.join("data", "noise")
    if args.scale_factor is None:
        args.scale_factor = 1.0 if labeled_mode else DEFAULT_SCALE_FACTOR

    failures: list[str] = []
    findings: list[str] = []

    # ---- 1. Raw file inventory ------------------------------------------
    print("=" * 72)
    print("[1] Raw file inventory")
    all_files = []
    if labeled_mode:
        inventory = [(args.data_dir, None)]
    else:
        inventory = ((args.vessel_dir, 1), (args.noise_dir, 0))
    for directory, label in inventory:
        try:
            files = find_data_files(directory)
        except DirectoryDataSourceError as exc:
            print(f"  FAIL: {exc}")
            return 1
        for path in files:
            with h5py.File(path, "r") as handle:
                keys = sorted(handle.keys())
                if DATASET_KEY in handle:
                    ds = handle[DATASET_KEY]
                    shape, dtype = ds.shape, ds.dtype
                else:
                    shape, dtype = None, None
                has_y = LABEL_KEY in handle
                has_dt = "datetime" in handle or "datetimes" in handle
            print(f"  {path}")
            print(f"      keys={keys}  '{DATASET_KEY}': shape={shape} dtype={dtype}")
            if DATASET_KEY not in keys:
                failures.append(f"{path}: missing '{DATASET_KEY}' (has {keys})")
            if labeled_mode and not has_y:
                failures.append(f"{path}: missing '{LABEL_KEY}'")
            if labeled_mode and not has_dt:
                findings.append(f"{os.path.basename(path)}: no datetime/datetimes (timestamps will be synthesized)")
            all_files.append((path, label, shape, dtype))

    dtypes = {str(d) for _, _, _, d in all_files if d is not None}
    if dtypes and dtypes != {"float64"}:
        findings.append(f"stored dtypes {sorted(dtypes)} (loader casts to float64 before scaling)")
    shapes = {s for _, _, s, _ in all_files if s is not None}
    ndims = {len(s) for s in shapes}
    if ndims and ndims != {3}:
        failures.append(f"unexpected feature ndim(s): {sorted(ndims)}")

    # ---- 2. Loader validation (labels, scaling, variance, segments) ------
    print("=" * 72)
    print("[2] Loader validation (sensitivity^2 scaling, labels, variance, segments)")
    try:
        if labeled_mode:
            loaded = load_labeled_directory_dataset(
                args.data_dir,
                scale_factor=args.scale_factor,
                expected_channels=args.expected_channels,
                expected_points=args.expected_points,
            )
        else:
            loaded = load_directory_dataset(
                args.vessel_dir,
                args.noise_dir,
                scale_factor=args.scale_factor,
                expected_channels=args.expected_channels,
                expected_points=args.expected_points,
            )
    except DirectoryDataSourceError as exc:
        print(f"  FAIL: {exc}")
        return 1

    X, y = loaded["X"], loaded["y"]
    log_db = 10.0 * np.log10(np.maximum(X, EPS))
    n_clamped = int((X < EPS).sum())
    clamp_pct = 100.0 * n_clamped / X.size
    unscaled_db = 10.0 * np.log10(np.maximum(X / args.scale_factor, EPS))
    print(f"  windows={X.shape[0]}  channels={X.shape[1]}  points={X.shape[2]}")
    print(f"  labels: vessel(1)={int((y == 1).sum())}  noise(0)={int((y == 0).sum())}")
    print(f"  scaled 10*log10 range: [{log_db.min():.2f}, {log_db.max():.2f}] dB")
    print(f"  values clamped at the 1e-23 epsilon: {n_clamped}/{X.size} ({clamp_pct:.4f}%)")
    print(f"  (without scaling everything would sit at {unscaled_db.min():.1f} dB)")
    per_window_var = log_db.var(axis=(1, 2))
    print(f"  log-scaled variance: total={log_db.var():.4g}  min per-window={per_window_var.min():.4g}")
    if clamp_pct > 1.0:
        findings.append(
            f"{clamp_pct:.2f}% of scaled values clamp at the 1e-23 epsilon "
            "(lower tail below the documented -180 dB floor)"
        )
    if np.any(per_window_var <= 0):
        failures.append("at least one window has zero variance after log scaling")
    if labeled_mode:
        n_file_dt = sum(1 for r in loaded["file_records"] if r.get("datetime_source") == "file")
        print(f"  labeled directory: timestamps from file={n_file_dt}  synthesized="
              f"{len(loaded['file_records']) - n_file_dt}")
        for record in loaded["file_records"]:
            print(f"    {os.path.basename(record['source'])}: "
                  f"vessel={record.get('n_vessel')} noise={record.get('n_noise')} "
                  f"timestamps={record.get('datetime_source')}")
    else:
        # labels match directories
        bad = 0
        for record in loaded["file_records"]:
            want = record["label"]
            idx = [i for i, s in enumerate(loaded["source_file"]) if s == record["source"]]
            if any(int(y[i]) != want for i in idx):
                bad += 1
        if bad:
            failures.append(f"{bad} file(s) whose labels do not match their directory")
        else:
            print("  labels match directories: OK")
    seg_count = len(set(loaded["segment_id"]))
    print(f"  segments: {seg_count} (files={len(loaded['file_records'])}; "
          f"roi_ids present: {any(r.get('roi_ids') is not None for r in loaded['file_records'])})")

    # ---- 3. Per-file reduction -------------------------------------------
    print("=" * 72)
    print(f"[3] Per-file reduction ({args.n_seconds}s instances, "
          f"overlap {args.n_overlapping_seconds}s, averaging={args.average_signals})")
    from data_splitter_hdf5 import TripletReducer

    seg = np.asarray(loaded["segment_id"])
    dts = np.asarray(loaded["datetimes"], dtype=object)
    total_instances = 0
    per_file = []
    for s in sorted(set(seg.tolist())):
        idx = np.nonzero(seg == s)[0]
        reducer = TripletReducer(
            X[idx], y[idx], dts[idx],
            n_seconds=args.n_seconds,
            n_overlapping_seconds=args.n_overlapping_seconds,
            average_signals=args.average_signals,
            apply_log=True,
        )
        _, y_red, _ = reducer.reduce_triplets()
        total_instances += len(y_red)
        src = os.path.basename(loaded["source_file"][idx[0]])
        n_vessel = int((y[idx] == 1).sum())
        n_noise = int((y[idx] == 0).sum())
        per_file.append((src, int(y[idx[0]]), len(idx), len(y_red)))
        print(f"  {src}: vessel={n_vessel} noise={n_noise}  "
              f"windows={len(idx)} -> instances={len(y_red)}")
    if total_instances == 0:
        failures.append("no complete instance could be formed in any file")
    print(f"  total instances: {total_instances}")

    # ---- 4. Fold feasibility ----------------------------------------------
    print("=" * 72)
    print("[4] Leave-one-day-out fold feasibility")
    day_counter = Counter(loaded["fold_day"])
    day_classes = {}
    for d in sorted(day_counter):
        cls = set(np.asarray(loaded["y"])[np.asarray(loaded["fold_day"]) == d].tolist())
        day_classes[d] = cls
        tag = "both classes" if cls == {0, 1} else f"ONE CLASS {sorted(cls)}"
        print(f"  day {d}: {day_counter[d]} windows, {tag}")
    try:
        folds = build_leave_one_day_folds(loaded)
        print(f"  folds: {len(folds)} -> {[f[0] for f in folds]}")
        for test_day, train_mask, test_mask in folds:
            tr = np.asarray(loaded["y"])[train_mask]
            te = np.asarray(loaded["y"])[test_mask]
            print(f"    fold test={test_day}: train classes={sorted(set(tr.tolist()))} "
                  f"n={len(tr)}  test classes={sorted(set(te.tolist()))} n={len(te)}")
    except DirectoryDataSourceError as exc:
        print(f"  folds cannot be built yet: {exc}")
        return _finish(failures, findings, folds_built=False)

    return _finish(failures, findings, folds_built=True)


def _finish(failures, findings, folds_built):
    print("=" * 72)
    print("[5] Summary")
    if findings:
        print("  Findings (discrepancies vs the documented layout):")
        for item in findings:
            print(f"    - {item}")
    else:
        print("  Findings: none")
    if failures:
        print("  FAILURES:")
        for item in failures:
            print(f"    - {item}")
        return 1
    print("  Validation: PASSED")
    if not folds_built:
        print("  Folds: NOT buildable yet (see [4]) -> exit code 2")
        return 2
    print("  Folds: buildable -> exit code 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())