#!/usr/bin/env python3
"""Fig. 5 data: member-wise SST-prior vs final-Hx cross-correlation.

For the oceanAssim1Run1 EAKF/QCF_RHF experiments at cycles 00, 03 and 06 UTC
this script recomputes, at every ORIGINAL clear-sky AMSU-A ch4 LACC footprint,

    corr_m = Pearson corr over the 50 paired members of
             prior OM_TMP[0, 0, :, :] sampled at the site
             and the member's final LACC Hx at the same raw observation.

The sampled means and ddof=1 covariance are validated against the saved
nr_sst_direction_audit.csv (float tolerance; mismatch is a hard failure).
DART final QC flags are read from the ocean-stage obs_seq.final and linked to
the footprints by final_filtered_id_1based.  No plots are produced.

Outputs (in --out-dir):
    fig5_sites.csv       one row per original clear-sky footprint
    fig5_members.npz     paired 50-member prior/Hx samples for auditing
    fig5_qc_summary.csv  per cycle/filter QC counts
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import plot_rmse

# ---------------------------------------------------------------------------
# Experiment layout (RUN_ROOT/oceanAssimXRunY/FILTER/{obs,dart,analysis,wrfout}/TIME)
# ---------------------------------------------------------------------------
SC = "oceanAssim1Run1"
WC = "oceanAssim0Run1"
FILTERS = ("EAKF", "QCF_RHF")
CYCLES = (0, 3, 6)
MEMBERS = tuple(plot_rmse.MEMBERS)
SENSOR = "AMSUA"
CHANNEL = 4
DOMAIN = "d01"
NOBS_RAW = 676
N_MEMBERS = len(MEMBERS)

# Sampling / geometry settings copied from the NR-assisted direction screen.
STATE_VAR = "OM_TMP"
STATE_LEVEL = 0
LOCAL_WINDOW_DEG = 1.0
MAX_LOCAL_WINDOW_DEG = 4.0

# Numerical tolerances.
AUDIT_RTOL = 1.0e-8
AUDIT_ATOL = 1.0e-8
DART_Y_RTOL = 1.0e-10
DART_Y_ATOL = 1.0e-6
PRIOR_FILTER_ATOL = 1.0e-8

AUDIT_COLUMNS = (
    "raw_obs_id_1based",
    "base_filtered_id_1based",
    "final_filtered_id_1based",
    "latitude",
    "longitude",
    "original_mask",
    "status",
    "sst_background_mean",
    "sst_nr",
    "sst_error_nr_minus_background",
    "hx_mean",
    "actual_observation",
    "innovation",
    "cov_sst_hx",
    "direction_score",
    "keep_final",
)

SITE_COLUMNS = (
    "cycle", "filter", "raw_id", "x", "y", "radius", "corr",
    "kept", "qc", "used", "cov", "innovation",
    # additional audit statistics
    "x_km", "y_km", "radius_km",
    "latitude", "longitude", "base_filtered_id", "final_filtered_id",
    "original_mask", "status", "sst_background_mean", "sst_nr",
    "sst_error_nr_minus_background", "hx_mean", "actual_observation",
    "direction_score", "keep_final", "n_members", "std_sst", "std_hx",
)

SUMMARY_COLUMNS = (
    "cycle", "filter", "n_original_clear_sky", "n_kept", "n_rejected",
    "n_dart_blocks", "n_qc2", "n_qc7", "n_used",
)

OBS_RE = re.compile(r"^\s*OBS\s+(\d+)\s*$")


class CrossCorrError(ValueError):
    """Raised whenever an input fails a required consistency check."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def cycle_datetime(cycle_hour: int) -> datetime:
    return plot_rmse.BASE_TIME + timedelta(hours=int(cycle_hour))


def cycle_tag(cycle_hour: int) -> str:
    t = cycle_datetime(cycle_hour)
    return f"{t.day:02d}_{t.hour:02d}_{t.minute:02d}"


def audit_path(root: Path, filt: str, cycle_hour: int) -> Path:
    tag = cycle_tag(cycle_hour)
    return (
        Path(root) / SC / filt / "obs" / tag / "producer"
        / "4assimilation" / "1convert_obs" / "single_assim_test"
        / f"LACC_{tag}_ch4_nr_sst_direction"
        / "nr_sst_direction_filter" / "nr_sst_direction_audit.csv"
    )


def hx_member_path(root: Path, filt: str, cycle_hour: int, member: str) -> Path:
    tag = cycle_tag(cycle_hour)
    return (
        Path(root) / SC / filt / "obs" / tag / "producer"
        / "3create_obs" / "hx_rttov" / "4ens_BT_LACC"
        / f"mem{member}" / SENSOR / f"BT_LACC_{tag}"
        / f"obs_{DOMAIN}_ch{CHANNEL}_totalline.txt"
    )


def prior_member_path(root: Path, filt: str, cycle_hour: int, member: str) -> Path:
    """Background ocean field used for the prior at this cycle.

    Cycle 00: the unmodified ocean in oceanAssim0Run1's analysis files (the
    original prior symlinks are broken).  Cycles 03/06: the previous
    oceanAssim1Run1 wrfout at the forecast end time, d01 domain.
    """
    tag = cycle_tag(cycle_hour)
    if int(cycle_hour) == 0:
        return (
            Path(root) / WC / filt / "analysis" / tag
            / f"analysis_{DOMAIN}.mem{member}"
        )
    t = cycle_datetime(cycle_hour)
    d02 = plot_rmse.member_file(Path(root), SC, filt, member, t)
    return d02.with_name(d02.name.replace("d02", "d01"))


def dart_final_path(root: Path, filt: str, cycle_hour: int) -> Path:
    tag = cycle_tag(cycle_hour)
    return Path(root) / SC / filt / "dart" / tag / "ocean" / "work" / "obs_seq.final"


def dart_obs_seq_out_path(root: Path, filt: str, cycle_hour: int) -> Path:
    tag = cycle_tag(cycle_hour)
    return Path(root) / SC / filt / "dart" / tag / "ocean" / "work" / "obs_seq.out"


def nr_tc_file(root: Path, cycle_hour: int) -> Path:
    return plot_rmse.nr_file(Path(root), cycle_datetime(cycle_hour))


# ---------------------------------------------------------------------------
# Small parsing / comparison helpers
# ---------------------------------------------------------------------------
def _close(a: float, b: float, rtol: float, atol: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol + rtol * abs(b)


def _check_close(value: float, reference: float, label: str,
                 rtol: float = AUDIT_RTOL, atol: float = AUDIT_ATOL) -> None:
    if not _close(float(value), float(reference), rtol, atol):
        raise CrossCorrError(
            f"{label}: computed {float(value)!r} != saved audit {float(reference)!r} "
            f"(rtol={rtol:g}, atol={atol:g})"
        )


def _parse_int(text: str, field: str, path: Path, rownum: int) -> int:
    if text is None or str(text).strip() == "":
        raise CrossCorrError(f"{path}: row {rownum}: missing {field}")
    try:
        value = float(str(text).strip())
    except ValueError as exc:
        raise CrossCorrError(f"{path}: row {rownum}: invalid {field}={text!r}") from exc
    if not math.isfinite(value) or not float(value).is_integer():
        raise CrossCorrError(f"{path}: row {rownum}: non-integer {field}={text!r}")
    return int(value)


def _parse_float(text: str, field: str, path: Path, rownum: int,
                 required: bool = True) -> float | None:
    if text is None or str(text).strip() == "":
        if required:
            raise CrossCorrError(f"{path}: row {rownum}: missing {field}")
        return None
    try:
        value = float(str(text).strip())
    except ValueError as exc:
        raise CrossCorrError(f"{path}: row {rownum}: invalid {field}={text!r}") from exc
    if not math.isfinite(value):
        raise CrossCorrError(f"{path}: row {rownum}: non-finite {field}={text!r}")
    return value


def _squeeze_leading_time(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr)
    while out.ndim > 2 and out.shape[0] == 1:
        out = out[0]
    return out


def _arrays_identical(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    a_nan = np.isnan(a.astype(float))
    b_nan = np.isnan(b.astype(float))
    if not np.array_equal(a_nan, b_nan):
        return False
    return bool(np.array_equal(a[~a_nan], b[~b_nan]))


# ---------------------------------------------------------------------------
# Audit CSV
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditRow:
    raw_id: int
    base_filtered_id: int | None
    final_filtered_id: int | None
    latitude: float
    longitude: float
    original_mask: int
    status: str
    sst_background_mean: float | None
    sst_nr: float | None
    sst_error_nr_minus_background: float | None
    hx_mean: float | None
    actual_observation: float | None
    innovation: float | None
    cov_sst_hx: float | None
    direction_score: float | None
    keep_final: int


def load_audit(path: Path) -> list[AuditRow]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing audit CSV: {path}")
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        missing = [c for c in AUDIT_COLUMNS if c not in fields]
        if missing:
            raise CrossCorrError(f"{path}: missing columns {missing}")
        raw_rows = list(reader)
    if not raw_rows:
        raise CrossCorrError(f"{path}: audit CSV has no rows")

    rows: list[AuditRow] = []
    seen_raw: set[int] = set()
    for idx, raw in enumerate(raw_rows, start=2):
        raw_id = _parse_int(raw.get("raw_obs_id_1based"), "raw_obs_id_1based", path, idx)
        if raw_id in seen_raw:
            raise CrossCorrError(f"{path}: row {idx}: duplicate raw_obs_id_1based {raw_id}")
        seen_raw.add(raw_id)
        if not (1 <= raw_id <= NOBS_RAW):
            raise CrossCorrError(f"{path}: row {idx}: raw_obs_id_1based {raw_id} outside 1..{NOBS_RAW}")
        original_mask = _parse_int(raw.get("original_mask"), "original_mask", path, idx)
        if original_mask not in (0, 1):
            raise CrossCorrError(f"{path}: row {idx}: invalid original_mask={original_mask}")
        keep_final = _parse_int(raw.get("keep_final"), "keep_final", path, idx)
        if keep_final not in (0, 1):
            raise CrossCorrError(f"{path}: row {idx}: invalid keep_final={keep_final}")
        latitude = _parse_float(raw.get("latitude"), "latitude", path, idx)
        longitude = _parse_float(raw.get("longitude"), "longitude", path, idx)
        status = (raw.get("status") or "").strip()

        if original_mask == 0:
            if keep_final != 0:
                raise CrossCorrError(
                    f"{path}: row {idx}: original_mask=0 but keep_final={keep_final}")
            rows.append(AuditRow(
                raw_id=raw_id, base_filtered_id=None, final_filtered_id=None,
                latitude=float(latitude), longitude=float(longitude),
                original_mask=0, status=status,
                sst_background_mean=None, sst_nr=None,
                sst_error_nr_minus_background=None, hx_mean=None,
                actual_observation=None, innovation=None, cov_sst_hx=None,
                direction_score=None, keep_final=0,
            ))
            continue

        base_id = _parse_int(raw.get("base_filtered_id_1based"),
                             "base_filtered_id_1based", path, idx)
        final_text = (raw.get("final_filtered_id_1based") or "").strip()
        final_id = (_parse_int(final_text, "final_filtered_id_1based", path, idx)
                    if final_text != "" else None)
        if keep_final == 1 and final_id is None:
            raise CrossCorrError(
                f"{path}: row {idx}: keep_final=1 but final_filtered_id_1based is empty")
        if keep_final == 0 and final_id is not None:
            raise CrossCorrError(
                f"{path}: row {idx}: keep_final=0 but final_filtered_id_1based={final_id}")
        rows.append(AuditRow(
            raw_id=raw_id,
            base_filtered_id=base_id,
            final_filtered_id=final_id,
            latitude=float(latitude),
            longitude=float(longitude),
            original_mask=1,
            status=status,
            sst_background_mean=float(_parse_float(
                raw.get("sst_background_mean"), "sst_background_mean", path, idx)),
            sst_nr=float(_parse_float(raw.get("sst_nr"), "sst_nr", path, idx)),
            sst_error_nr_minus_background=float(_parse_float(
                raw.get("sst_error_nr_minus_background"),
                "sst_error_nr_minus_background", path, idx)),
            hx_mean=float(_parse_float(raw.get("hx_mean"), "hx_mean", path, idx)),
            actual_observation=float(_parse_float(
                raw.get("actual_observation"), "actual_observation", path, idx)),
            innovation=float(_parse_float(raw.get("innovation"), "innovation", path, idx)),
            cov_sst_hx=float(_parse_float(raw.get("cov_sst_hx"), "cov_sst_hx", path, idx)),
            direction_score=float(_parse_float(
                raw.get("direction_score"), "direction_score", path, idx)),
            keep_final=keep_final,
        ))

    rows.sort(key=lambda r: r.raw_id)
    clear = [r for r in rows if r.original_mask == 1]
    kept_ids = sorted(r.final_filtered_id for r in clear if r.keep_final == 1)
    if kept_ids != list(range(1, len(kept_ids) + 1)):
        raise CrossCorrError(
            f"{path}: final_filtered_id_1based values are not contiguous 1..N: {kept_ids}")
    return rows


# ---------------------------------------------------------------------------
# Hx text files
# ---------------------------------------------------------------------------
def read_hx_column(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Hx file: {path}")
    try:
        values = np.loadtxt(path, ndmin=2, dtype=float)
    except ValueError as exc:
        raise CrossCorrError(f"{path}: cannot read numeric Hx column: {exc}") from exc
    if values.shape != (NOBS_RAW, 1):
        raise CrossCorrError(
            f"{path}: expected shape ({NOBS_RAW}, 1), got {values.shape}")
    column = values[:, 0]
    if not np.all(np.isfinite(column)):
        raise CrossCorrError(f"{path}: non-finite Hx values")
    return column


def load_hx_samples(root: Path, filt: str, cycle_hour: int,
                    raw_ids: np.ndarray) -> np.ndarray:
    """Return (n_sites, n_members) final Hx values indexed by raw_id - 1."""
    positions = np.asarray(raw_ids, dtype=int) - 1
    out = np.empty((len(positions), N_MEMBERS), dtype=float)
    for mi, member in enumerate(MEMBERS):
        column = read_hx_column(hx_member_path(root, filt, cycle_hour, member))
        out[:, mi] = column[positions]
    return out


# ---------------------------------------------------------------------------
# Prior netCDF fields and vectorised site sampling
# ---------------------------------------------------------------------------
def read_prior_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing prior file: {path}")
    with Dataset(path) as nc:
        for name in ("XLAT", "XLONG", "LANDMASK", STATE_VAR):
            if name not in nc.variables:
                raise CrossCorrError(f"{path}: missing variable {name}")
        lats = np.asarray(np.ma.filled(nc.variables["XLAT"][:], np.nan), dtype=float)
        lons = np.asarray(np.ma.filled(nc.variables["XLONG"][:], np.nan), dtype=float)
        land = np.asarray(np.ma.filled(nc.variables["LANDMASK"][:], np.nan), dtype=float)
        var = nc.variables[STATE_VAR]
        if var.ndim == 4:
            raw = var[0, STATE_LEVEL, :, :]
        elif var.ndim == 3:
            raw = var[0, :, :]
        else:
            raise CrossCorrError(
                f"{path}: {STATE_VAR} has unsupported dimensions {var.dimensions}")
        field = np.asarray(np.ma.filled(raw, np.nan), dtype=float)
    lats = _squeeze_leading_time(lats)
    lons = _squeeze_leading_time(lons)
    land = _squeeze_leading_time(land)
    if not (lats.shape == lons.shape == land.shape == field.shape):
        raise CrossCorrError(
            f"{path}: grid shapes disagree: lat {lats.shape}, lon {lons.shape}, "
            f"LANDMASK {land.shape}, {STATE_VAR} {field.shape}")
    if not (np.isfinite(lats).all() and np.isfinite(lons).all()):
        raise CrossCorrError(f"{path}: non-finite XLAT/XLONG")
    return lats, lons, land, field


def load_prior_stack(root: Path, filt: str, cycle_hour: int
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all 50 prior members, enforcing identical geometry and mask."""
    ref_lats = ref_lons = ref_land = None
    fields: list[np.ndarray] = []
    ref_path = None
    for member in MEMBERS:
        path = prior_member_path(root, filt, cycle_hour, member)
        lats, lons, land, field = read_prior_file(path)
        if ref_lats is None:
            ref_lats, ref_lons, ref_land = lats, lons, land
            ref_path = path
        else:
            if (lats.shape != ref_lats.shape or lons.shape != ref_lats.shape
                    or land.shape != ref_lats.shape):
                raise CrossCorrError(
                    f"Geometry mismatch at cycle {cycle_hour} {filt} member {member} "
                    f"({path}): shape differs from {ref_path}")
            if not np.array_equal(lats, ref_lats) or not np.array_equal(lons, ref_lons):
                raise CrossCorrError(
                    f"Geometry mismatch at cycle {cycle_hour} {filt} member {member} "
                    f"({path}): XLAT/XLONG differ from {ref_path}")
            if not np.array_equal(land, ref_land):
                raise CrossCorrError(
                    f"Geometry mismatch at cycle {cycle_hour} {filt} member {member} "
                    f"({path}): LANDMASK differs from {ref_path}")
        fields.append(field)
    if not fields:
        raise CrossCorrError("No prior members configured")
    return ref_lats, ref_lons, ref_land, np.stack(fields, axis=0)


def sample_prior_at_sites(lats: np.ndarray, lons: np.ndarray, land: np.ndarray,
                          stack: np.ndarray, site_lats: np.ndarray,
                          site_lons: np.ndarray, site_raw_ids: np.ndarray | None = None
                          ) -> np.ndarray:
    """Vectorised 50-member sampling at all sites.

    Mirrors diag_LACC_lag_cov_innovation.sample_point: water is LANDMASK == 0,
    the nearest grid cell must be water, local windows of 1 -> 2 -> 4 deg are
    used until at least three water vertices are available, and extrapolation
    is refused.  Each site builds ONE LinearNDInterpolator over
    (lon, lat) whose values are the 50 member values per vertex; evaluating it
    returns the 50 paired member samples in one call.
    """
    n_members = stack.shape[0]
    if stack.shape[1:] != lats.shape:
        raise CrossCorrError(
            f"Prior stack shape {stack.shape} does not match grid {lats.shape}")
    water = np.isfinite(land) & (land == 0.0)
    finite_all = np.all(np.isfinite(stack), axis=0)
    support_base = water & finite_all
    if int(support_base.sum()) < 3:
        raise CrossCorrError(
            f"Only {int(support_base.sum())} finite water points in prior grid; "
            f"cannot interpolate")

    site_lats = np.asarray(site_lats, dtype=float)
    site_lons = np.asarray(site_lons, dtype=float)
    if site_lats.shape != site_lons.shape or site_lats.ndim != 1:
        raise CrossCorrError("Site coordinates must be equal-length 1-D arrays")
    out = np.empty((site_lats.size, n_members), dtype=float)

    for si, (target_lat, target_lon) in enumerate(zip(site_lats, site_lons)):
        raw_label = (f"raw observation {int(site_raw_ids[si])}"
                     if site_raw_ids is not None else f"site {si + 1}")
        if not (math.isfinite(target_lat) and math.isfinite(target_lon)):
            raise CrossCorrError(f"{raw_label}: non-finite site coordinates")

        dist = plot_rmse.latlon_distance_km(lats, lons, target_lat, target_lon)
        nearest_flat = int(np.argmin(np.where(np.isfinite(dist), dist, np.inf)))
        nearest_cell = np.unravel_index(nearest_flat, lats.shape)
        if not bool(water[nearest_cell]):
            raise CrossCorrError(
                f"{raw_label}: nearest grid cell to ({target_lat:.4f}, "
                f"{target_lon:.4f}) has LANDMASK={land[nearest_cell]!r} (not water); "
                f"refusing to sample an ocean variable there")

        window = LOCAL_WINDOW_DEG
        while True:
            subset = (
                support_base
                & (np.abs(lats - target_lat) <= window)
                & (np.abs(lons - target_lon) <= window)
            )
            if int(subset.sum()) >= 3:
                break
            if window >= MAX_LOCAL_WINDOW_DEG:
                raise CrossCorrError(
                    f"{raw_label}: fewer than 3 water points within "
                    f"{MAX_LOCAL_WINDOW_DEG:g} deg of ({target_lat:.4f}, "
                    f"{target_lon:.4f}); refusing to extrapolate")
            window = min(window * 2.0, MAX_LOCAL_WINDOW_DEG)

        points = np.column_stack((lons[subset], lats[subset]))
        values = stack[:, subset].T  # (n_subset, n_members)
        try:
            interp = LinearNDInterpolator(points, values, fill_value=np.nan)
            result = np.asarray(interp(target_lon, target_lat), dtype=float)
        except QhullError as exc:
            raise CrossCorrError(
                f"{raw_label}: triangulation failed near ({target_lat:.4f}, "
                f"{target_lon:.4f}): {exc}") from exc
        result = result.reshape(n_members)
        if not np.all(np.isfinite(result)):
            raise CrossCorrError(
                f"{raw_label}: ({target_lat:.4f}, {target_lon:.4f}) is outside the "
                f"triangulation of the water support; refusing to extrapolate")
        out[si, :] = result
    return out


# ---------------------------------------------------------------------------
# Paired-member moments / Pearson correlation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemberMoments:
    n: int
    mean_x: float
    mean_y: float
    std_x: float
    std_y: float
    cov: float
    corr: float


def paired_moments(x: np.ndarray, y: np.ndarray) -> MemberMoments:
    """Sample means, ddof=1 std/cov and Pearson correlation over paired members.

    Constant member vectors are treated exactly as in the direction screen
    (zero deviations, no rounding residual).
    """
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if x_arr.shape != y_arr.shape:
        raise CrossCorrError(
            f"paired_moments needs equal lengths, got {x_arr.shape} and {y_arr.shape}")
    n = int(x_arr.size)
    if n < 2:
        raise CrossCorrError(f"paired_moments needs at least 2 members, got {n}")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise CrossCorrError("paired_moments received non-finite member values")
    x_const = bool(np.all(x_arr == x_arr[0]))
    y_const = bool(np.all(y_arr == y_arr[0]))
    mean_x = float(x_arr[0]) if x_const else float(np.mean(x_arr))
    mean_y = float(y_arr[0]) if y_const else float(np.mean(y_arr))
    dx = np.zeros(n, dtype=float) if x_const else x_arr - mean_x
    dy = np.zeros(n, dtype=float) if y_const else y_arr - mean_y
    cov = float(np.sum(dx * dy) / (n - 1))
    var_x = float(np.sum(dx * dx) / (n - 1))
    var_y = float(np.sum(dy * dy) / (n - 1))
    std_x = math.sqrt(var_x) if var_x > 0.0 else 0.0
    std_y = math.sqrt(var_y) if var_y > 0.0 else 0.0
    if std_x == 0.0 or std_y == 0.0:
        corr = float("nan")
    else:
        corr = float(cov / (std_x * std_y))
    return MemberMoments(n=n, mean_x=mean_x, mean_y=mean_y,
                         std_x=std_x, std_y=std_y, cov=cov, corr=corr)


# ---------------------------------------------------------------------------
# DART obs_seq.final
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DartBlock:
    obs_num: int
    y: float
    qc_first: int
    qc: int


def _integer_token(value: float, label: str, path: Path) -> int:
    if not math.isfinite(value) or abs(value - round(value)) > 1.0e-9:
        raise CrossCorrError(f"{path}: {label} is not an integer: {value!r}")
    return int(round(value))


def _maybe_integer(value: float) -> int | None:
    if not math.isfinite(value) or abs(value - round(value)) > 1.0e-9:
        return None
    return int(round(value))


def _extract_block_qc(block_lines: list[str], numeric_lines: list[list[float]],
                      path: Path, obs_num: int) -> tuple[int, int]:
    # Explicit QC keyword is preferred when present.
    for idx, raw in enumerate(block_lines):
        stripped = raw.strip()
        if stripped.upper() == "QC" or stripped.upper().startswith("QC "):
            after: list[float] = []
            for tail in block_lines[idx + 1:]:
                text = tail.strip()
                if not text:
                    continue
                try:
                    vals = [float(tok) for tok in text.split()]
                except ValueError:
                    break
                after.extend(vals)
            if len(after) < 2:
                raise CrossCorrError(
                    f"{path}: OBS {obs_num}: QC block has fewer than 2 values")
            qc_first = _integer_token(after[-2], "QC", path)
            qc = _integer_token(after[-1], "final QC", path)
            if qc not in (2, 7):
                raise CrossCorrError(
                    f"{path}: OBS {obs_num}: unexpected final QC={qc} (expected 2 or 7)")
            return qc_first, qc

    # Standard DART final block: 11 scalar copies immediately followed by
    # 2 QC values at offsets 11 and 12.  The link triplet, obdef, loc3d and
    # trailing metadata (e.g. observation error variance) come later and
    # must never be searched for QC values.
    if len(numeric_lines) < 13:
        raise CrossCorrError(
            f"{path}: OBS {obs_num}: expected 11 scalar copies and 2 QC "
            f"values, got {len(numeric_lines)} numeric lines")
    qc_first = _integer_token(numeric_lines[11][-1], "QC", path)
    qc = _integer_token(numeric_lines[12][-1], "final QC", path)
    if qc not in (2, 7):
        raise CrossCorrError(
            f"{path}: OBS {obs_num}: unexpected final QC={qc} (expected 2 or 7)")
    return qc_first, qc


def parse_obs_seq_final(path: Path) -> list[DartBlock]:
    """Parse DART ASCII obs_seq.final blocks (OBS n, scalar copies, 2 QC)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing DART obs_seq.final: {path}")
    lines = path.read_text(errors="replace").splitlines()
    starts: list[tuple[int, int]] = []
    for idx, line in enumerate(lines):
        match = OBS_RE.match(line)
        if match:
            starts.append((idx, int(match.group(1))))
    if not starts:
        raise CrossCorrError(f"{path}: no OBS blocks found")

    blocks: list[DartBlock] = []
    seen: set[int] = set()
    for bi, (start, obs_num) in enumerate(starts):
        if obs_num in seen:
            raise CrossCorrError(f"{path}: duplicate OBS block number {obs_num}")
        seen.add(obs_num)
        end = starts[bi + 1][0] if bi + 1 < len(starts) else len(lines)
        block_lines = lines[start + 1:end]
        numeric_lines: list[list[float]] = []
        for raw in block_lines:
            text = raw.strip()
            if not text:
                continue
            try:
                vals = [float(tok) for tok in text.split()]
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in vals):
                raise CrossCorrError(
                    f"{path}: OBS {obs_num}: non-finite numeric line {text!r}")
            numeric_lines.append(vals)
        if not numeric_lines:
            raise CrossCorrError(f"{path}: OBS {obs_num}: no numeric values")
        y = float(numeric_lines[0][0])
        qc_first, qc = _extract_block_qc(block_lines, numeric_lines, path, obs_num)
        blocks.append(DartBlock(obs_num=obs_num, y=y,
                                qc_first=qc_first, qc=qc))
    return blocks


def apply_dart_qc(audit_rows: list[AuditRow], blocks: list[DartBlock],
                  path: Path) -> dict[int, tuple[int, int]]:
    """Link DART blocks by final_filtered_id_1based; return raw_id -> (qc, used)."""
    kept_rows = [r for r in audit_rows if r.original_mask == 1 and r.keep_final == 1]
    expected_ids = sorted(r.final_filtered_id for r in kept_rows)
    block_by_id = {b.obs_num: b for b in blocks}
    if len(block_by_id) != len(blocks):
        raise CrossCorrError(f"{path}: duplicate OBS block numbers")
    if len(blocks) != len(kept_rows):
        raise CrossCorrError(
            f"{path}: DART block count {len(blocks)} != audit final kept count "
            f"{len(kept_rows)}")
    if sorted(block_by_id) != expected_ids:
        raise CrossCorrError(
            f"{path}: DART OBS numbers {sorted(block_by_id)} != audit "
            f"final_filtered_id_1based {expected_ids}")
    result: dict[int, tuple[int, int]] = {}
    for row in audit_rows:
        if row.original_mask != 1 or row.keep_final == 0:
            continue
        block = block_by_id[row.final_filtered_id]
        if not _close(block.y, float(row.actual_observation),
                      DART_Y_RTOL, DART_Y_ATOL):
            raise CrossCorrError(
                f"{path}: OBS {block.obs_num} (raw_id {row.raw_id}): DART y="
                f"{block.y!r} != audit actual_observation={row.actual_observation!r}")
        result[row.raw_id] = (int(block.qc), 1 if block.qc == 2 else 0)
    return result


# ---------------------------------------------------------------------------
# Cycle/filter computation
# ---------------------------------------------------------------------------
def compute_cycle_filter(root: Path, filt: str, cycle_hour: int) -> dict:
    root = Path(root)
    tag = cycle_tag(cycle_hour)
    apath = audit_path(root, filt, cycle_hour)
    audit_rows = load_audit(apath)
    clear = [r for r in audit_rows if r.original_mask == 1]
    if not clear:
        raise CrossCorrError(f"{apath}: no original clear-sky observations")

    raw_ids = np.asarray([r.raw_id for r in clear], dtype=int)
    site_lats = np.asarray([r.latitude for r in clear], dtype=float)
    site_lons = np.asarray([r.longitude for r in clear], dtype=float)

    hx_samples = load_hx_samples(root, filt, cycle_hour, raw_ids)
    lats, lons, land, stack = load_prior_stack(root, filt, cycle_hour)
    prior_samples = sample_prior_at_sites(
        lats, lons, land, stack, site_lats, site_lons, raw_ids)

    blocks = parse_obs_seq_final(dart_final_path(root, filt, cycle_hour))
    qc_map = apply_dart_qc(audit_rows, blocks, dart_final_path(root, filt, cycle_hour))

    clat, clon, cpres = plot_rmse.read_nr_tc_center(nr_tc_file(root, cycle_hour))
    x_km, y_km = mwr_cache.relative_km(site_lats, site_lons, clat, clon)
    radius_km = np.hypot(x_km, y_km)

    rows: list[dict] = []
    corrs = np.empty(len(clear), dtype=float)
    covs = np.empty(len(clear), dtype=float)
    for i, row in enumerate(clear):
        x_m = prior_samples[i, :]
        y_m = hx_samples[i, :]
        moments = paired_moments(x_m, y_m)
        label = f"cycle {cycle_hour} {filt} raw_id {row.raw_id}"
        _check_close(moments.mean_x, float(row.sst_background_mean),
                     f"{label}: sst_background_mean")
        _check_close(moments.mean_y, float(row.hx_mean), f"{label}: hx_mean")
        _check_close(moments.cov, float(row.cov_sst_hx), f"{label}: cov_sst_hx")
        corrs[i] = moments.corr
        covs[i] = moments.cov
        if row.keep_final == 1:
            qc, used = qc_map[row.raw_id]
            final_id = int(row.final_filtered_id)
        else:
            qc, used = -1, 0
            final_id = -1
        rows.append({
            "cycle": int(cycle_hour),
            "filter": filt,
            "raw_id": int(row.raw_id),
            "x": float(x_km[i]),
            "y": float(y_km[i]),
            "radius": float(radius_km[i]),
            "corr": float(moments.corr),
            "kept": int(row.keep_final),
            "qc": int(qc),
            "used": int(used),
            "cov": float(moments.cov),
            "innovation": float(row.innovation),
            "x_km": float(x_km[i]),
            "y_km": float(y_km[i]),
            "radius_km": float(radius_km[i]),
            "latitude": float(row.latitude),
            "longitude": float(row.longitude),
            "base_filtered_id": int(row.base_filtered_id),
            "final_filtered_id": final_id,
            "original_mask": int(row.original_mask),
            "status": row.status,
            "sst_background_mean": float(row.sst_background_mean),
            "sst_nr": float(row.sst_nr),
            "sst_error_nr_minus_background": float(row.sst_error_nr_minus_background),
            "hx_mean": float(row.hx_mean),
            "actual_observation": float(row.actual_observation),
            "direction_score": float(row.direction_score),
            "keep_final": int(row.keep_final),
            "n_members": int(moments.n),
            "std_sst": float(moments.std_x),
            "std_hx": float(moments.std_y),
        })

    qc_counts = {2: 0, 7: 0}
    for block in blocks:
        qc_counts[block.qc] += 1
    n_kept = sum(1 for r in clear if r.keep_final == 1)
    return {
        "cycle": int(cycle_hour),
        "filter": filt,
        "tag": tag,
        "rows": rows,
        "prior_samples": prior_samples,
        "hx_samples": hx_samples,
        "raw_ids": raw_ids,
        "corr": corrs,
        "cov": covs,
        "center": (float(clat), float(clon), float(cpres)),
        "n_original_clear_sky": len(clear),
        "n_kept": n_kept,
        "n_rejected": len(clear) - n_kept,
        "n_dart_blocks": len(blocks),
        "n_qc2": qc_counts[2],
        "n_qc7": qc_counts[7],
        "n_used": qc_counts[2],
    }


# ---------------------------------------------------------------------------
# Cross-filter validations
# ---------------------------------------------------------------------------
def validate_cycle0_priors_between_filters(results: list[dict]) -> None:
    cycle0 = {res["filter"]: res for res in results if res["cycle"] == 0}
    if len(cycle0) != len(FILTERS):
        raise CrossCorrError("cycle 0 results missing for one or more filters")
    a = cycle0[FILTERS[0]]
    b = cycle0[FILTERS[1]]
    if not np.array_equal(a["raw_ids"], b["raw_ids"]):
        raise CrossCorrError("cycle 0 raw_id sets differ between filters")
    if not np.allclose(a["prior_samples"], b["prior_samples"],
                       rtol=0.0, atol=PRIOR_FILTER_ATOL, equal_nan=True):
        diff = float(np.nanmax(np.abs(a["prior_samples"] - b["prior_samples"])))
        raise CrossCorrError(
            f"cycle 0 prior samples differ between {FILTERS[0]} and {FILTERS[1]}: "
            f"max|diff|={diff:g}")


def assert_cycle0_corr_identical(results: list[dict]) -> None:
    cycle0 = {res["filter"]: res for res in results if res["cycle"] == 0}
    if len(cycle0) != len(FILTERS):
        raise CrossCorrError("cycle 0 results missing for one or more filters")
    a = cycle0[FILTERS[0]]
    b = cycle0[FILTERS[1]]
    if not np.array_equal(a["raw_ids"], b["raw_ids"]):
        raise CrossCorrError("cycle 0 raw_id sets differ between filters")
    if not _arrays_identical(a["corr"], b["corr"]):
        finite = np.isfinite(a["corr"]) & np.isfinite(b["corr"])
        max_diff = float(np.max(np.abs(a["corr"][finite] - b["corr"][finite]))) \
            if finite.any() else float("nan")
        raise CrossCorrError(
            f"cycle 0 correlations are not identical between {FILTERS[0]} and "
            f"{FILTERS[1]} (max|diff|={max_diff:g})")


def compare_cycle0_obs_seq_out(root: Path) -> dict:
    """Byte-compare the cycle-00 ocean-stage obs_seq.out of both filters."""
    paths = [dart_obs_seq_out_path(root, filt, 0) for filt in FILTERS]
    data = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing DART obs_seq.out: {path}")
        data.append(Path(path).read_bytes())
    return {
        "paths": [str(p) for p in paths],
        "sizes": [len(d) for d in data],
        "sha256": [hashlib.sha256(d).hexdigest() for d in data],
        "identical": bool(data[0] == data[1]),
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def _write_dataframe_atomic(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp_name, index=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}.", suffix=".npz.tmp")
    os.close(fd)
    try:
        with open(tmp_name, "wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def write_outputs(out_dir: Path, results: list[dict]) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for res in results:
        all_rows.extend(res["rows"])
    sites_df = pd.DataFrame.from_records(all_rows, columns=list(SITE_COLUMNS))
    sites_path = _write_dataframe_atomic(sites_df, out_dir / "fig5_sites.csv")

    cycles = np.asarray([r["cycle"] for r in all_rows], dtype=int)
    filters = np.asarray([r["filter"] for r in all_rows], dtype=str)
    raw_ids = np.asarray([r["raw_id"] for r in all_rows], dtype=int)
    prior = (np.concatenate([res["prior_samples"] for res in results], axis=0)
             if all_rows else np.zeros((0, N_MEMBERS), dtype=float))
    hx = (np.concatenate([res["hx_samples"] for res in results], axis=0)
          if all_rows else np.zeros((0, N_MEMBERS), dtype=float))
    arrays = {
        "cycle": cycles,
        "filter": filters,
        "raw_id": raw_ids,
        "members": np.asarray(MEMBERS, dtype=str),
        "prior_om_tmp": prior,
        "hx": hx,
        "corr": np.asarray([r["corr"] for r in all_rows], dtype=float),
        "cov": np.asarray([r["cov"] for r in all_rows], dtype=float),
        "latitude": np.asarray([r["latitude"] for r in all_rows], dtype=float),
        "longitude": np.asarray([r["longitude"] for r in all_rows], dtype=float),
        "kept": np.asarray([r["kept"] for r in all_rows], dtype=int),
        "qc": np.asarray([r["qc"] for r in all_rows], dtype=int),
        "used": np.asarray([r["used"] for r in all_rows], dtype=int),
        "innovation": np.asarray([r["innovation"] for r in all_rows], dtype=float),
    }
    members_path = _save_npz_atomic(out_dir / "fig5_members.npz", arrays)

    summary_rows = [{
        "cycle": res["cycle"],
        "filter": res["filter"],
        "n_original_clear_sky": res["n_original_clear_sky"],
        "n_kept": res["n_kept"],
        "n_rejected": res["n_rejected"],
        "n_dart_blocks": res["n_dart_blocks"],
        "n_qc2": res["n_qc2"],
        "n_qc7": res["n_qc7"],
        "n_used": res["n_used"],
    } for res in results]
    summary_df = pd.DataFrame.from_records(summary_rows, columns=list(SUMMARY_COLUMNS))
    summary_path = _write_dataframe_atomic(
        summary_df, out_dir / "fig5_qc_summary.csv")
    return {"sites": sites_path, "members": members_path, "summary": summary_path}


def run(root: Path, out_dir: Path) -> dict:
    root = Path(root)
    results: list[dict] = []
    for cycle_hour in CYCLES:
        for filt in FILTERS:
            results.append(compute_cycle_filter(root, filt, cycle_hour))
    validate_cycle0_priors_between_filters(results)
    assert_cycle0_corr_identical(results)
    obs_cmp = compare_cycle0_obs_seq_out(root)
    paths = write_outputs(out_dir, results)

    print("QC summary (original clear-sky footprints):")
    for res in results:
        print(
            f"  cycle={res['cycle']:02d} filter={res['filter']}: "
            f"original_clear_sky={res['n_original_clear_sky']} "
            f"kept={res['n_kept']} rejected={res['n_rejected']} "
            f"dart_blocks={res['n_dart_blocks']} qc2={res['n_qc2']} "
            f"qc7={res['n_qc7']} used={res['n_used']}")
    print(
        "cycle 0 ocean obs_seq.out byte comparison: "
        f"identical={obs_cmp['identical']} sizes={obs_cmp['sizes']} "
        f"sha256={obs_cmp['sha256']}")
    for key, path in paths.items():
        print(f"Saved {path}")
    return {
        "results": results,
        "obs_seq_out_comparison": obs_cmp,
        "paths": paths,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT,
                        help="Experiment run root (default: plot_rmse.ROOT)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Directory for fig5 data outputs")
    args = parser.parse_args(argv)
    run(args.root, args.out_dir)


if __name__ == "__main__":
    main()
