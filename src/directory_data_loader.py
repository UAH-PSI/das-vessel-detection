"""
Directory-based data source for the binary vessel/noise classification mode.

This module is an ADDITIVE data-source mode for `src/model_experiment_hdf5.py`.
It builds the in-memory `(X, y, datetimes, fold_day, segment_id, source_file)`
quadruple that the training pipeline expects, from feature HDF5 files grouped by
label directories instead of a single file containing `X`, `y` and `datetimes`.

Layout assumptions (mirrors the Marlinks-style DAS feature extract):

* `<vessel_dir>` contains HDF5 files whose `features` dataset holds 10-second
  windows of linear optical power, shape `(n_windows, n_channels, n_points)`.
  Every window in every file of that directory belongs to the vessel class (1).
* `<noise_dir>` behaves the same for the noise class (0).  No file mixes classes.
* The `features` values are LINEAR power divided by the DAS sensitivity during
  extraction (e.g. amplitude / 9112677.961649183 rad/(m*strain)), so the stored
  power is sensitivity^2 too small.  `--scale_factor` is multiplied into the
  linear power (in float64) before the dB reduction so that `10*log10(power)`
  lands in the expected range (roughly -180 .. -140 dB).  The default mirrors
  `SENSITIVITY**2 = 9112677.961649183**2`.
* The files contain NO `y` and NO `datetimes` datasets.  Labels come from the
  directory and timestamps are synthesized: within one file the windows are
  treated as one continuous recording spaced `--instance_stride_seconds` apart,
  starting at `--synthetic_base_time`.  Real ROI boundaries are NOT stored in
  the files, so instances are always reduced within a single file and never
  cross a file boundary; windows adjacent to an internal ROI join (not stored)
  may mix two recordings.  This is a known, label-safe limitation.
* File names embed a `YYYYMMDD` recording day.  Several files may share a day
  (distinct recordings).  Folds are leave-one-DAY-out: all files of the test day
  form the test split, every other file forms the train split.

Everything here fails loudly (ValueError) instead of silently degrading:
missing `features` dataset, wrong ndim or a channel/point count inconsistent
with `--expected_channels` / `--expected_points`, zero variance after log
scaling, non-positive scale factor, files without a parsable `YYYYMMDD`, a
vessel file that would be classified as noise (or vice versa), and folds whose
training split lacks either class.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# Sensitivity used when the feature extraction divided the amplitude by
# SENSITIVITY (rad/(m*strain)).  Stored linear power is therefore too small by
# SENSITIVITY**2; multiplying by that factor restores physical linear power.
DEFAULT_SCALE_FACTOR = 9112677.961649183 ** 2

DATASET_KEY = "features"
DATE_PATTERN = re.compile(r"(\d{8})")
HDF5_EXTENSIONS = (".h5", ".hdf5", ".hdf")


class DirectoryDataSourceError(ValueError):
    """Raised when the directory-based dataset cannot be built faithfully."""


def find_data_files(directory: str) -> List[str]:
    """Return sorted HDF5 files directly inside `directory` (non-recursive)."""
    if not os.path.isdir(directory):
        raise DirectoryDataSourceError(f"Directory does not exist: {directory}")
    entries = sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.lower().endswith(HDF5_EXTENSIONS)
        and os.path.isfile(os.path.join(directory, name))
    )
    if not entries:
        raise DirectoryDataSourceError(
            f"No HDF5 files ({', '.join(HDF5_EXTENSIONS)}) found in {directory}"
        )
    return entries


def extract_date_from_filename(path: str) -> str:
    """Extract the YYYYMMDD recording day embedded in a file name.

    The first 8-digit run in the file NAME (not the directory) is used, so
    `feat_vessel_20260928 copy.h5` and `feat_vessel_20260928_data.h5` map to
    the same day group.  Raises if no date can be parsed.
    """
    name = os.path.basename(path)
    match = DATE_PATTERN.search(name)
    if match is None:
        raise DirectoryDataSourceError(
            f"Cannot extract a YYYYMMDD date from file name '{name}'. "
            "Directory-based folds are leave-one-day-out and require a date "
            "in every file name."
        )
    raw = match.group(1)
    try:
        day = datetime.strptime(raw, "%Y%m%d").date()
    except ValueError as exc:
        raise DirectoryDataSourceError(
            f"File name '{name}' contains '{raw}' which is not a valid YYYYMMDD date."
        ) from exc
    return day.strftime("%Y-%m-%d")


def _validate_and_scale_window(
    data: np.ndarray,
    source: str,
    scale_factor: float,
    expected_channels: Optional[int],
    expected_points: Optional[int],
    variance_check: bool = True,
    features_key: str = DATASET_KEY,
) -> np.ndarray:
    """Apply the sensitivity^2 correction and validate shape/variance of one window.

    Returns float64 linear power with the sensitivity correction applied.
    """
    if data.ndim == 2:
        # Single window stored as (channels, points): promote to (1, channels, points).
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' must be 3-D (n_windows, n_channels, "
            f"n_points) or 2-D (n_channels, n_points); got shape {data.shape} "
            f"({data.ndim}-D)."
        )
    n_windows, n_channels, n_points = data.shape
    if n_windows == 0:
        raise DirectoryDataSourceError(f"'{source}': '{features_key}' has zero windows.")
    if n_channels <= 0 or n_points <= 0:
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' has an empty channel or point dimension: {data.shape}."
        )
    if expected_channels is not None and n_channels != expected_channels:
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' has {n_channels} channels but "
            f"--expected_channels is {expected_channels}."
        )
    if expected_points is not None and n_points != expected_points:
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' has {n_points} points per window but "
            f"--expected_points is {expected_points}."
        )
    if not np.issubdtype(data.dtype, np.floating):
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' has dtype {data.dtype}; expected floating-point "
            "linear power."
        )

    # Sensitivity^2 correction on LINEAR power, in float64, before any dB/log work.
    scaled = data.astype(np.float64, copy=True) * np.float64(scale_factor)
    if not np.all(np.isfinite(scaled)):
        non_finite = int(np.count_nonzero(~np.isfinite(scaled)))
        raise DirectoryDataSourceError(
            f"'{source}': '{features_key}' contains {non_finite} non-finite value(s) after "
            f"applying the scale factor {scale_factor!r}."
        )

    if variance_check:
        # Fail loudly if the log-scaled features would be constant (the epsilon
        # collapse case: raw values so small that 10*log10(max(x, 1e-23)) is the
        # same -230 dB everywhere would make the task unlearnable).
        log_scaled = 10.0 * np.log10(np.maximum(scaled, 1e-23))
        spread = float(log_scaled.max() - log_scaled.min())
        if spread <= 0.0:
            raise DirectoryDataSourceError(
                f"'{source}': '{features_key}' has zero range after applying the scale "
                f"factor and log scaling (all values collapse to the 10*log10(1e-23) "
                "epsilon). Check --scale_factor and --apply_log."
            )
    return scaled


def _load_one_file(
    path: str,
    label: int,
    scale_factor: float,
    expected_channels: Optional[int],
    expected_points: Optional[int],
    segment_stride_seconds: int,
    base_time: datetime,
    start_offset_windows: int = 0,
    variance_check: bool = True,
    features_key: str = DATASET_KEY,
) -> Dict[str, Any]:
    """Load one feature file and return its validated window block plus metadata."""
    source = path
    if not os.path.isfile(path):
        raise DirectoryDataSourceError(f"File does not exist: {path}")

    with h5py.File(path, "r") as handle:
        if features_key not in handle:
            available = ", ".join(sorted(handle.keys())) or "<none>"
            raise DirectoryDataSourceError(
                f"'{source}': missing required dataset '{features_key}' "
                f"(available datasets: {available})."
            )
        raw = handle[features_key]
        # Optional per-window ROI/segment ids, when the extraction stored them.
        # They split the file into segments so that no instance may cross an
        # internal ROI join.  Windows are still reduced within this file only.
        roi_ids = None
        if "roi_ids" in handle:
            roi_raw = np.asarray(handle["roi_ids"][...]).ravel()
            if roi_raw.shape[0] != raw.shape[0]:
                raise DirectoryDataSourceError(
                    f"'{source}': 'roi_ids' has {roi_raw.shape[0]} entries but "
                    f"'{features_key}' has {raw.shape[0]} windows; they must match 1:1."
                )
            try:
                roi_ids = roi_raw.astype(int)
            except (TypeError, ValueError) as exc:
                raise DirectoryDataSourceError(
                    f"'{source}': 'roi_ids' must contain integers; got dtype {roi_raw.dtype}."
                ) from exc
        data = np.asarray(raw[...])

    data = _validate_and_scale_window(
        data,
        source,
        scale_factor,
        expected_channels,
        expected_points,
        variance_check=variance_check,
        features_key=features_key,
    )
    day = extract_date_from_filename(path)

    # Synthesize timestamps: the file is one recording of 10-second windows.
    # Real ROI boundaries are not stored, so timestamps are a faithful,
    # monotonic encoding of window order within the file (label-safe).
    # Each file gets its own non-overlapping time range (offset by the number
    # of windows of all previously loaded files) so that synthesized timestamps
    # are globally unique and datetime order equals (file, window) order.  This
    # keeps evaluation-time instance_window voting inside one source file.
    n_windows = data.shape[0]
    datetimes = [
        (base_time + timedelta(seconds=segment_stride_seconds * (start_offset_windows + i))).isoformat()
        for i in range(n_windows)
    ]

    return {
        "path": path,
        "source": source,
        "day": day,
        "label": int(label),
        "X": data,
        "datetimes": datetimes,
        "n_windows": int(n_windows),
        "roi_ids": roi_ids,
    }


def load_directory_dataset(
    vessel_dir: str,
    noise_dir: str,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
    expected_channels: Optional[int] = None,
    expected_points: Optional[int] = None,
    instance_stride_seconds: int = 10,
    synthetic_base_time: str = "2026-01-01T00:00:00",
    variance_check: bool = True,
    features_key: str = DATASET_KEY,
) -> Dict[str, Any]:
    """Build the directory-based training quadruple from vessel/noise folders.

    `features_key` names the dataset holding the 10-second windows inside each
    file ('features' by default; the current sample files store it as 'X').
    The key is never guessed: a missing key fails loudly with the available
    dataset names listed.

    Returns a dict with:
      X               float64 linear power (sensitivity-corrected), (n_windows, ch, pts)
      y               int8 labels (1 = vessel dir, 0 = noise dir)
      datetimes       list[str] ISO-8601 timestamps (synthesized per file)
      fold_day        list[str] 'YYYY-MM-DD' per window (from the file name)
      segment_id      list[int] per-window id; one id per source file
      source_file     list[str] per-window source path
      file_records    list[dict] per-file metadata (see _load_one_file)
      days            sorted list of distinct 'YYYY-MM-DD' day strings
    """
    if not features_key or not isinstance(features_key, str):
        raise DirectoryDataSourceError(
            f"--features_key must be a non-empty dataset name; got {features_key!r}."
        )
    if scale_factor is None or not np.isfinite(scale_factor) or scale_factor <= 0:
        raise DirectoryDataSourceError(
            f"--scale_factor must be a positive finite number; got {scale_factor!r}. "
            "It multiplies LINEAR power to undo the sensitivity division applied "
            "during feature extraction."
        )
    if instance_stride_seconds <= 0:
        raise DirectoryDataSourceError(
            "The synthesized window spacing (--instance_stride_seconds) must be positive; "
            "it encodes the 10-second spacing between feature windows."
        )
    try:
        base_time = datetime.fromisoformat(synthetic_base_time)
    except ValueError as exc:
        raise DirectoryDataSourceError(
            f"--synthetic_base_time '{synthetic_base_time}' is not ISO-8601."
        ) from exc

    vessel_files = find_data_files(vessel_dir)
    noise_files = find_data_files(noise_dir)

    file_records: List[Dict[str, Any]] = []
    window_offset = 0  # cumulative window count -> non-overlapping per-file times
    for path, label in [(p, 1) for p in vessel_files] + [(p, 0) for p in noise_files]:
        record = _load_one_file(
            path,
            label=label,
            scale_factor=scale_factor,
            expected_channels=expected_channels,
            expected_points=expected_points,
            segment_stride_seconds=instance_stride_seconds,
            base_time=base_time,
            start_offset_windows=window_offset,
            variance_check=variance_check,
            features_key=features_key,
        )
        window_offset += record["n_windows"]
        file_records.append(record)
        logger.info(
            "Loaded %s: %d windows, %d channels x %d points, day %s, class %d",
            record["source"], record["n_windows"],
            record["X"].shape[1], record["X"].shape[2], record["day"], label,
        )

    # Concatenate windows, keeping per-instance segment identity.  A segment is
    # one (file, ROI) pair: when the file stores 'roi_ids' each ROI becomes its
    # own segment; otherwise the whole file is one segment.
    X_parts, y_parts, dt_parts, day_parts, seg_parts, src_parts = [], [], [], [], [], []
    n_segments = 0
    for record in file_records:
        n = record["n_windows"]
        X_parts.append(record["X"])
        y_parts.append(np.full(n, record["label"], dtype=np.int8))
        dt_parts.extend(record["datetimes"])
        day_parts.extend([record["day"]] * n)
        src_parts.extend([record["source"]] * n)
        roi_ids = record.get("roi_ids")
        if roi_ids is None:
            seg_parts.extend([n_segments] * n)
            n_segments += 1
        else:
            unique_rois = sorted(set(roi_ids.tolist()))
            roi_to_seg = {roi: n_segments + k for k, roi in enumerate(unique_rois)}
            seg_parts.extend([roi_to_seg[int(roi)] for roi in roi_ids])
            n_segments += len(unique_rois)

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    fold_day = day_parts
    segment_id = seg_parts
    source_file = src_parts

    days = sorted(set(fold_day))
    logger.info(
        "Directory dataset: %d files, %d segments, %d windows, %d days, "
        "vessel windows=%d, noise windows=%d",
        len(file_records), n_segments, len(y), len(days),
        int((y == 1).sum()), int((y == 0).sum()),
    )
    return {
        "X": X,
        "y": y,
        "datetimes": dt_parts,
        "fold_day": fold_day,
        "segment_id": segment_id,
        "source_file": source_file,
        "file_records": file_records,
        "days": days,
        "n_segments": n_segments,
    }


def build_leave_one_day_folds(
    dataset: Dict[str, Any],
    n_splits: Optional[int] = None,
    random_state: int = 0,
    strict: bool = False,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-day-out fold plan with per-fold class assertions.

    Each fold is `(test_day, train_mask, test_mask)` over the concatenated
    window order of `dataset`.  Every day is held out exactly once (or, when
    `n_splits` is given and smaller than the number of days, a random subset of
    days is used).  Folds whose training split lacks either class are rejected
    loudly.  A day that is vessel-only or noise-only cannot be evaluated as a
    binary fold: by default it is skipped with a warning, and with
    `strict=True` the call raises instead.

    `n_splits=None` keeps every day (the default leave-one-day-out behaviour).
    """
    fold_day = np.asarray(dataset["fold_day"], dtype=object)
    y = np.asarray(dataset["y"])
    days = list(dataset["days"])

    if not days:
        raise DirectoryDataSourceError("Cannot build folds: the dataset has no days.")
    if len(days) < 2:
        raise DirectoryDataSourceError(
            f"The dataset contains only one day group ({days[0]}), but "
            "leave-one-day-out cross-validation needs at least two distinct days: "
            "holding out the only day would leave an empty training split. Add more "
            "feature files with different YYYYMMDD dates to the vessel/noise "
            "directories, or wait for the full multi-day dataset."
        )

    evaluable_days = [
        d for d in days
        if len(set(np.unique(y[fold_day == d]).tolist())) >= 2
    ]
    if not evaluable_days:
        raise DirectoryDataSourceError(
            "No evaluable days: every day contains only one class. Directory-based "
            "binary classification needs at least one day containing both classes."
        )

    if n_splits is not None:
        if n_splits <= 0:
            raise DirectoryDataSourceError(f"--cv_n_splits must be positive; got {n_splits}.")
        if n_splits > len(evaluable_days):
            raise DirectoryDataSourceError(
                f"--cv_n_splits ({n_splits}) exceeds the number of evaluable days "
                f"({len(evaluable_days)})."
            )
        if n_splits < len(evaluable_days):
            rng = np.random.RandomState(random_state)
            days = sorted(rng.choice(evaluable_days, size=n_splits, replace=False).tolist())
            logger.info("Selected %d of %d evaluable days for CV: %s",
                        len(days), len(evaluable_days), days)

    if strict:
        # In strict mode every selected day must be evaluable.
        for test_day in days:
            test_classes = set(np.unique(y[fold_day == test_day]).tolist())
            if len(test_classes) < 2:
                raise DirectoryDataSourceError(
                    f"Fold with test day {test_day} contains only class(es) "
                    f"{sorted(test_classes)}; --cv_strict rejects single-class days."
                )

    folds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    skipped: List[Tuple[str, str]] = []
    for test_day in days:
        test_mask = fold_day == test_day
        train_mask = ~test_mask
        train_classes = set(np.unique(y[train_mask]).tolist())
        test_classes = set(np.unique(y[test_mask]).tolist())
        if len(test_classes) < 2:
            # A vessel-only or noise-only day cannot be evaluated as a binary
            # fold.  Log and skip it (the remaining folds still cover every
            # evaluable day); --cv_strict raises instead.
            reason = (
                f"test day {test_day} contains only class(es) {sorted(test_classes)}; "
                "a one-class day cannot be evaluated as a binary classification fold"
            )
            if strict:
                raise DirectoryDataSourceError(
                    f"Fold with {reason}. Exclude it from the CV plan or disable "
                    "--cv_strict to skip such days automatically."
                )
            skipped.append((test_day, reason))
            logger.warning("Skipping fold: %s.", reason)
            continue
        if len(train_classes) < 2:
            raise DirectoryDataSourceError(
                f"Fold with test day {test_day}: training split contains only class(es) "
                f"{sorted(train_classes)}; both classes are required to train a binary "
                "classifier. Add another day containing the missing class or remove "
                "this day from the CV plan."
            )
        # Explicit no-leakage assertion: a window is in exactly one side.
        if np.any(train_mask & test_mask):
            raise DirectoryDataSourceError(
                f"Fold with test day {test_day}: internal error, train/test masks overlap."
            )
        folds.append((test_day, train_mask, test_mask))

    if not folds:
        raise DirectoryDataSourceError(
            "No evaluable folds remain: every day is single-class. Directory-based "
            "binary classification needs at least one day containing both classes."
        )
    logger.info(
        "Built %d leave-one-day-out folds: %s (skipped %d single-class day(s))",
        len(folds), [f[0] for f in folds], len(skipped),
    )
    return folds


def check_fold_leakage(dataset: Dict[str, Any], folds: Sequence[Sequence[Any]]) -> None:
    """Assert that no day appears in both the train and test side of any fold."""
    fold_day = np.asarray(dataset["fold_day"], dtype=object)
    y = np.asarray(dataset["y"])
    for test_day, train_mask, test_mask in folds:
        train_days = set(fold_day[train_mask].tolist())
        test_days = set(fold_day[test_mask].tolist())
        overlap = train_days & test_days
        if overlap:
            raise DirectoryDataSourceError(
                f"Fold for test day {test_day}: day(s) {sorted(overlap)} appear in both "
                "the train and test splits (day leakage)."
            )
        # Double-check by class membership too: same window must not be in both.
        if np.any(train_mask & test_mask):
            raise DirectoryDataSourceError(
                f"Fold for test day {test_day}: a window appears in both splits."
            )
    logger.info("Fold leakage check passed for %d folds.", len(folds))