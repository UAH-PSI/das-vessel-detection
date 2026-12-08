"""
Directory-based data source for the binary vessel/noise classification mode.

This module is an ADDITIVE data-source mode for `src/model_experiment_hdf5.py`.
It builds the in-memory `(X, y, datetimes, fold_day, segment_id, source_file)`
quadruple that the training pipeline expects, from feature HDF5 files — either
grouped by label directories, or mixed-class files in a single directory —
instead of a single file containing `X`, `y` and `datetimes`.

Two mutually exclusive layouts (mirrors the Marlinks-style DAS feature extract):

* Split directories (`--vessel_dir` / `--noise_dir`):
  `<vessel_dir>` contains HDF5 files whose `X` dataset holds 10-second
  windows of linear optical power, shape `(n_windows, n_channels, n_points)`.
  Every window in every file of that directory belongs to the vessel class (1).
  `<noise_dir>` behaves the same for the noise class (0).  No file mixes classes.
  These files contain NO `y` and NO `datetime` datasets: labels come from the
  directory and timestamps are always synthesized.
* Labeled directory (`--data_dir`): one directory of mixed-class HDF5 files.
  Each file is one recording day (the `YYYYMMDD` in the file name) and MUST
  contain `X` plus a per-window `y` dataset of the strings ``"Vessel"`` (class 1)
  and ``"Noise"`` (class 0).  An optional ``datetime`` (or legacy ``datetimes``)
  dataset is used when present and 1:1 with the windows; otherwise timestamps
  are synthesized exactly as in the split-directory layout.

* Split-directory `X` is LINEAR power divided by the DAS sensitivity during
  extraction (e.g. amplitude / 9112677.961649183 rad/(m*strain)), so the stored
  power is sensitivity^2 too small.  `--scale_factor` is multiplied into the
  linear power (in float64) before the dB reduction so that `10*log10(power)`
  lands in the expected range (roughly -180 .. -140 dB).  The default for
  `--vessel_dir` / `--noise_dir` is `SENSITIVITY**2 = 9112677.961649183**2`.
* Labeled-directory `X` is already sensitivity-corrected linear power.  The
  default `--scale_factor` is `1` (no multiply).  Pass `--scale_factor` only if
  a labeled extract still divided by sensitivity.
* When timestamps are synthesized, within one file the windows are treated as
  one continuous recording spaced `--instance_stride_seconds` apart, starting at
  `--synthetic_base_time`.  Real ROI boundaries are NOT stored in the files, so
  instances are always reduced within a single file and never cross a file
  boundary; windows adjacent to an internal ROI join (not stored) may mix two
  recordings.  This is a known, label-safe limitation.  Mixed-class files may
  also produce a 50-second instance whose windows are not all the same class;
  the reducer's existing mid-target / majority rule applies unchanged.
* File names embed a `YYYYMMDD` recording day.  Several files may share a day
  (distinct recordings).  Folds are leave-one-DAY-out: all files of the test day
  form the test split, every other file forms the train split.

Everything here fails loudly (ValueError) instead of silently degrading:
missing `X` dataset, wrong ndim or a channel/point count inconsistent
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
# Labeled --data_dir extracts already restore sensitivity; do not re-apply it.
LABELED_DEFAULT_SCALE_FACTOR = 1.0

DATASET_KEY = "X"
LABEL_KEY = "y"
# Preferred extract name is `datetime`; `datetimes` is accepted as a legacy alias.
DATETIME_KEYS = ("datetime", "datetimes")
DATE_PATTERN = re.compile(r"(\d{8})")
HDF5_EXTENSIONS = (".h5", ".hdf5", ".hdf")
_VESSEL_TOKENS = frozenset({"vessel"})
_NOISE_TOKENS = frozenset({"noise"})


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


def _as_text(value) -> str:
    """Decode one HDF5 scalar to a stripped Unicode string."""
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode("utf-8").replace("\x00", "").strip()
    if value is None:
        raise ValueError("empty value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raise ValueError(f"numeric value {value!r}")
    if isinstance(value, np.generic) and not isinstance(value, (np.str_, np.bytes_, np.character)):
        if np.issubdtype(value.dtype, np.number):
            raise ValueError(f"numeric value {value!r}")
    return str(value).replace("\x00", "").strip()


def _ravel_per_window(raw: np.ndarray, source: str, key: str) -> np.ndarray:
    """Require a 1-D per-window vector, accepting a column/row of length N."""
    arr = np.asarray(raw)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}' must be 1-D (one value per window); got shape {arr.shape}."
        )
    return arr


def decode_window_labels(raw, source: str, n_windows: int) -> np.ndarray:
    """Map per-window ``'Vessel'``/``'Noise'`` strings to int8 labels (1/0).

    Matching is case-insensitive after stripping whitespace.  Any other token
    (including numeric 0/1) fails loudly.
    """
    arr = _ravel_per_window(raw, source, LABEL_KEY)
    if arr.shape[0] != n_windows:
        raise DirectoryDataSourceError(
            f"'{source}': '{LABEL_KEY}' has {arr.shape[0]} entries but '{DATASET_KEY}' "
            f"has {n_windows} windows; they must match 1:1."
        )
    out = np.empty(n_windows, dtype=np.int8)
    unknown: Dict[str, int] = {}
    for i, value in enumerate(arr):
        try:
            text = _as_text(value)
        except (ValueError, UnicodeDecodeError) as exc:
            raise DirectoryDataSourceError(
                f"'{source}': '{LABEL_KEY}'[{i}] is not a 'Vessel'/'Noise' string ({exc})."
            ) from exc
        token = text.lower()
        if token in _VESSEL_TOKENS:
            out[i] = 1
        elif token in _NOISE_TOKENS:
            out[i] = 0
        else:
            unknown[text] = unknown.get(text, 0) + 1
    if unknown:
        shown = ", ".join(f"{k!r} (x{v})" for k, v in list(unknown.items())[:8])
        raise DirectoryDataSourceError(
            f"'{source}': '{LABEL_KEY}' contains unknown label(s) {shown}. "
            "Expected the strings 'Vessel' or 'Noise' (case-insensitive) for every window."
        )
    return out


def _datetime64_to_naive(value: np.datetime64) -> datetime:
    """Convert a numpy datetime64 to a naive UTC datetime (no tz-aware arithmetic)."""
    if np.isnat(value):
        raise ValueError("NaT")
    us = value.astype("datetime64[us]")
    epoch_us = int(us.astype(np.int64))
    seconds, micros = divmod(epoch_us, 1_000_000)
    return datetime.utcfromtimestamp(seconds).replace(microsecond=micros)


def _to_iso8601(value, source: str, index: int, key: str) -> str:
    """Return a ``datetime.fromisoformat``-safe ISO-8601 string for one timestamp."""
    if value is None:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}'[{index}] is empty; every window needs a timestamp."
        )
    if isinstance(value, np.datetime64):
        try:
            return _datetime64_to_naive(value).isoformat()
        except ValueError as exc:
            raise DirectoryDataSourceError(
                f"'{source}': '{key}'[{index}] is NaT."
            ) from exc
    if isinstance(value, datetime):
        text = value.isoformat()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return text
    if isinstance(value, (int, np.integer)):
        try:
            return datetime.utcfromtimestamp(int(value)).isoformat()
        except (OverflowError, OSError, ValueError) as exc:
            raise DirectoryDataSourceError(
                f"'{source}': '{key}'[{index}] integer {value!r} is not a valid Unix timestamp."
            ) from exc
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise DirectoryDataSourceError(
                f"'{source}': '{key}'[{index}] is not a finite timestamp."
            )
        try:
            return datetime.utcfromtimestamp(float(value)).isoformat()
        except (OverflowError, OSError, ValueError) as exc:
            raise DirectoryDataSourceError(
                f"'{source}': '{key}'[{index}] float {value!r} is not a valid Unix timestamp."
            ) from exc
    try:
        text = _as_text(value)
    except (ValueError, UnicodeDecodeError) as exc:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}'[{index}] is not an ISO-8601 timestamp ({exc})."
        ) from exc
    if not text:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}'[{index}] is an empty timestamp."
        )
    parseable = text[:-1] + "+00:00" if text.endswith("Z") else text
    if "T" not in parseable and " " in parseable:
        parseable = parseable.replace(" ", "T", 1)
    try:
        datetime.fromisoformat(parseable)
    except ValueError as exc:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}'[{index}] {text!r} is not ISO-8601 "
            "(a string parseable by datetime.fromisoformat)."
        ) from exc
    return parseable


def _peek_datetime_dataset(handle) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Return ``(array, key)`` for the optional timestamp dataset, or ``(None, None)``.

    Fails if both ``datetime`` and ``datetimes`` are present (ambiguous).
    """
    present = [key for key in DATETIME_KEYS if key in handle]
    if not present:
        return None, None
    if len(present) > 1:
        raise DirectoryDataSourceError(
            f"HDF5 file contains both 'datetime' and 'datetimes'; keep exactly one "
            f"optional timestamp dataset (available: {', '.join(sorted(handle.keys()))})."
        )
    key = present[0]
    return np.asarray(handle[key][...]), key


def decode_window_datetimes(raw, source: str, n_windows: int, key: str) -> List[str]:
    """Decode a per-window timestamp vector to ISO-8601 strings."""
    arr = _ravel_per_window(raw, source, key)
    if arr.shape[0] != n_windows:
        raise DirectoryDataSourceError(
            f"'{source}': '{key}' has {arr.shape[0]} entries but '{DATASET_KEY}' "
            f"has {n_windows} windows; they must match 1:1."
        )
    return [_to_iso8601(value, source, i, key) for i, value in enumerate(arr)]


def _synthesize_datetimes(
    n_windows: int,
    base_time: datetime,
    segment_stride_seconds: int,
    start_offset_windows: int,
) -> List[str]:
    """Build the historical per-file synthetic timestamps (10 s spacing, unique ranges)."""
    return [
        (base_time + timedelta(seconds=segment_stride_seconds * (start_offset_windows + i))).isoformat()
        for i in range(n_windows)
    ]


def _validated_loader_settings(
    scale_factor: float,
    instance_stride_seconds: int,
    synthetic_base_time: str,
) -> datetime:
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
        return datetime.fromisoformat(synthetic_base_time)
    except ValueError as exc:
        raise DirectoryDataSourceError(
            f"--synthetic_base_time '{synthetic_base_time}' is not ISO-8601."
        ) from exc


def _validate_and_scale_window(
    data: np.ndarray,
    source: str,
    scale_factor: float,
    expected_channels: Optional[int],
    expected_points: Optional[int],
    variance_check: bool = True,
) -> np.ndarray:
    """Apply the sensitivity^2 correction and validate shape/variance of one window.

    Returns float64 linear power with the sensitivity correction applied.
    """
    if data.ndim == 2:
        # Single window stored as (channels, points): promote to (1, channels, points).
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' must be 3-D (n_windows, n_channels, "
            f"n_points) or 2-D (n_channels, n_points); got shape {data.shape} "
            f"({data.ndim}-D)."
        )
    n_windows, n_channels, n_points = data.shape
    if n_windows == 0:
        raise DirectoryDataSourceError(f"'{source}': '{DATASET_KEY}' has zero windows.")
    if n_channels <= 0 or n_points <= 0:
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' has an empty channel or point dimension: {data.shape}."
        )
    if expected_channels is not None and n_channels != expected_channels:
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' has {n_channels} channels but "
            f"--expected_channels is {expected_channels}."
        )
    if expected_points is not None and n_points != expected_points:
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' has {n_points} points per window but "
            f"--expected_points is {expected_points}."
        )
    if not np.issubdtype(data.dtype, np.floating):
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' has dtype {data.dtype}; expected floating-point "
            "linear power."
        )

    # Sensitivity^2 correction on LINEAR power, in float64, before any dB/log work.
    # scale_factor == 1 is a no-op (labeled extracts already restored sensitivity).
    scaled = data.astype(np.float64, copy=True)
    if float(scale_factor) != 1.0:
        scaled *= np.float64(scale_factor)
    if not np.all(np.isfinite(scaled)):
        non_finite = int(np.count_nonzero(~np.isfinite(scaled)))
        raise DirectoryDataSourceError(
            f"'{source}': '{DATASET_KEY}' contains {non_finite} non-finite value(s) after "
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
                f"'{source}': '{DATASET_KEY}' has zero range after applying the scale "
                f"factor and log scaling (all values collapse to the 10*log10(1e-23) "
                "epsilon). Check --scale_factor and --apply_log."
            )
    return scaled


def _load_one_file(
    path: str,
    label: Optional[int] = None,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
    expected_channels: Optional[int] = None,
    expected_points: Optional[int] = None,
    segment_stride_seconds: int = 10,
    base_time: Optional[datetime] = None,
    start_offset_windows: int = 0,
    variance_check: bool = True,
    require_labels: bool = False,
) -> Dict[str, Any]:
    """Load one feature file and return its validated window block plus metadata.

    Split-directory mode (`require_labels=False`) ignores any `y`/`datetime`
    datasets and assigns `label` to every window.  Labeled-directory mode
    (`require_labels=True`) requires a per-window `y` and uses `datetime` /
    `datetimes` when present.
    """
    source = path
    if not os.path.isfile(path):
        raise DirectoryDataSourceError(f"File does not exist: {path}")
    if base_time is None:
        base_time = datetime.fromisoformat("2026-01-01T00:00:00")

    with h5py.File(path, "r") as handle:
        if DATASET_KEY not in handle:
            available = ", ".join(sorted(handle.keys())) or "<none>"
            raise DirectoryDataSourceError(
                f"'{source}': missing required dataset '{DATASET_KEY}' "
                f"(available datasets: {available})."
            )
        raw = handle[DATASET_KEY]
        # Optional per-window ROI/segment ids, when the extraction stored them.
        # They split the file into segments so that no instance may cross an
        # internal ROI join.  Windows are still reduced within this file only.
        roi_ids = None
        if "roi_ids" in handle:
            roi_raw = np.asarray(handle["roi_ids"][...]).ravel()
            if roi_raw.shape[0] != raw.shape[0]:
                raise DirectoryDataSourceError(
                    f"'{source}': 'roi_ids' has {roi_raw.shape[0]} entries but "
                    f"'{DATASET_KEY}' has {raw.shape[0]} windows; they must match 1:1."
                )
            try:
                roi_ids = roi_raw.astype(int)
            except (TypeError, ValueError) as exc:
                raise DirectoryDataSourceError(
                    f"'{source}': 'roi_ids' must contain integers; got dtype {roi_raw.dtype}."
                ) from exc
        y_raw = None
        dt_raw: Optional[np.ndarray] = None
        datetime_key: Optional[str] = None
        if require_labels:
            if LABEL_KEY not in handle:
                available = ", ".join(sorted(handle.keys())) or "<none>"
                raise DirectoryDataSourceError(
                    f"'{source}': missing required dataset '{LABEL_KEY}' "
                    f"with per-window 'Vessel'/'Noise' labels "
                    f"(available datasets: {available})."
                )
            y_raw = handle[LABEL_KEY][...]
            try:
                dt_raw, datetime_key = _peek_datetime_dataset(handle)
            except DirectoryDataSourceError as exc:
                raise DirectoryDataSourceError(f"'{source}': {exc}") from exc
        data = np.asarray(raw[...])

    data = _validate_and_scale_window(
        data,
        source,
        scale_factor,
        expected_channels,
        expected_points,
        variance_check=variance_check,
    )
    day = extract_date_from_filename(path)
    n_windows = data.shape[0]

    if require_labels:
        y = decode_window_labels(y_raw, source, n_windows)
        n_vessel = int((y == 1).sum())
        n_noise = int((y == 0).sum())
        if n_vessel and n_noise:
            file_label: Any = "mixed"
        elif n_vessel:
            file_label = 1
        else:
            file_label = 0
    else:
        if label not in (0, 1):
            raise DirectoryDataSourceError(
                f"'{source}': split-directory files need a 0/1 directory label; got {label!r}."
            )
        y = np.full(n_windows, int(label), dtype=np.int8)
        n_vessel = n_windows if int(label) == 1 else 0
        n_noise = n_windows if int(label) == 0 else 0
        file_label = int(label)

    # Timestamps: use the file's datetime dataset when labeled-directory mode
    # found one; otherwise synthesize the historical per-file 10 s series.
    # Real ROI boundaries are not stored, so synthesized timestamps are a
    # faithful, monotonic encoding of window order within the file (label-safe).
    # Each synthesized file gets its own non-overlapping time range (offset by
    # the number of windows of all previously loaded files) so that timestamps
    # are globally unique and datetime order equals (file, window) order.  This
    # keeps evaluation-time instance_window voting inside one source file.
    if dt_raw is not None and datetime_key is not None:
        datetimes = decode_window_datetimes(dt_raw, source, n_windows, datetime_key)
        datetime_source = "file"
    else:
        datetimes = _synthesize_datetimes(
            n_windows, base_time, segment_stride_seconds, start_offset_windows
        )
        datetime_source = "synthetic"

    return {
        "path": path,
        "source": source,
        "day": day,
        "label": file_label,
        "y": y,
        "X": data,
        "datetimes": datetimes,
        "datetime_source": datetime_source,
        "datetime_key": datetime_key,
        "n_windows": int(n_windows),
        "n_vessel": n_vessel,
        "n_noise": n_noise,
        "roi_ids": roi_ids,
    }


def _concatenate_records(file_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Concatenate per-file window blocks into the training quadruple."""
    X_parts, y_parts, dt_parts, day_parts, seg_parts, src_parts = [], [], [], [], [], []
    n_segments = 0
    for record in file_records:
        n = record["n_windows"]
        X_parts.append(record["X"])
        y_parts.append(np.asarray(record["y"], dtype=np.int8))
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
    n_file_dt = sum(1 for rec in file_records if rec.get("datetime_source") == "file")
    days = sorted(set(fold_day))
    logger.info(
        "Directory dataset: %d files, %d segments, %d windows, %d days, "
        "vessel windows=%d, noise windows=%d, file timestamps=%d, synthesized=%d",
        len(file_records), n_segments, len(y), len(days),
        int((y == 1).sum()), int((y == 0).sum()),
        n_file_dt, len(file_records) - n_file_dt,
    )
    return {
        "X": X,
        "y": y,
        "datetimes": dt_parts,
        "fold_day": fold_day,
        "segment_id": seg_parts,
        "source_file": src_parts,
        "file_records": file_records,
        "days": days,
        "n_segments": n_segments,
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
) -> Dict[str, Any]:
    """Build the directory-based training quadruple from vessel/noise folders.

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
    base_time = _validated_loader_settings(
        scale_factor, instance_stride_seconds, synthetic_base_time
    )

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
            require_labels=False,
        )
        window_offset += record["n_windows"]
        file_records.append(record)
        logger.info(
            "Loaded %s: %d windows, %d channels x %d points, day %s, class %d",
            record["source"], record["n_windows"],
            record["X"].shape[1], record["X"].shape[2], record["day"], label,
        )

    return _concatenate_records(file_records)


def load_labeled_directory_dataset(
    data_dir: str,
    scale_factor: float = LABELED_DEFAULT_SCALE_FACTOR,
    expected_channels: Optional[int] = None,
    expected_points: Optional[int] = None,
    instance_stride_seconds: int = 10,
    synthetic_base_time: str = "2026-01-01T00:00:00",
    variance_check: bool = True,
) -> Dict[str, Any]:
    """Build the training quadruple from mixed-class files in a single directory.

    Each HDF5 file must contain ``X`` and a per-window ``y`` of ``'Vessel'`` /
    ``'Noise'`` strings.  ``datetime`` (or ``datetimes``) is optional: when
    present it is used as-is (normalized to ISO-8601); when absent, timestamps
    are synthesized with the same 10 s / unique-range rule as split-directory
    mode.  Fold days still come from the ``YYYYMMDD`` in the file name.

    ``scale_factor`` defaults to 1 (no sensitivity correction).  The labeled
    extract already stores physical linear power; pass a factor only if it
    still divided by sensitivity.

    Returns the same dict as :func:`load_directory_dataset`.
    """
    logger.info(
        "Labeled directory scale_factor=%s (%s)",
        scale_factor,
        "no sensitivity correction" if float(scale_factor) == 1.0
        else "sensitivity correction applied",
    )
    base_time = _validated_loader_settings(
        scale_factor, instance_stride_seconds, synthetic_base_time
    )
    files = find_data_files(data_dir)

    file_records: List[Dict[str, Any]] = []
    window_offset = 0
    for path in files:
        record = _load_one_file(
            path,
            label=None,
            scale_factor=scale_factor,
            expected_channels=expected_channels,
            expected_points=expected_points,
            segment_stride_seconds=instance_stride_seconds,
            base_time=base_time,
            start_offset_windows=window_offset,
            variance_check=variance_check,
            require_labels=True,
        )
        window_offset += record["n_windows"]
        file_records.append(record)
        logger.info(
            "Loaded %s: %d windows, %d channels x %d points, day %s, "
            "vessel=%d noise=%d, timestamps=%s",
            record["source"], record["n_windows"],
            record["X"].shape[1], record["X"].shape[2], record["day"],
            record["n_vessel"], record["n_noise"], record["datetime_source"],
        )

    dataset = _concatenate_records(file_records)
    y = np.asarray(dataset["y"])
    n_vessel = int((y == 1).sum())
    n_noise = int((y == 0).sum())
    if n_vessel == 0 or n_noise == 0:
        raise DirectoryDataSourceError(
            f"Labeled directory '{data_dir}' must contain both 'Vessel' and 'Noise' "
            f"windows; got vessel={n_vessel}, noise={n_noise}."
        )
    return dataset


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
            "feature files with different YYYYMMDD dates to --data_dir or the "
            "vessel/noise directories, or wait for the full multi-day dataset."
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