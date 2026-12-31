#!/usr/bin/env python3
"""DATA-only Fig6/Fig7 extraction for the WC/SC OM_TMP pathway.

Fig6: SC analysis vs prior first-layer OM_TMP at 00/03/06 UTC.
Fig7: 3-hour cycle series (00/03/06, leads 0..3 h) for WC/SC x EAKF/QCF_RHF
and OM_TMP, TSK, HFX, T2.

T2 (all-surface) and TSK (ocean) ensemble-mean RMSE scores are taken verbatim
from the prior mwr_ensmean CSV outputs in --ens-dir.  OM_TMP layer 0 and HFX
(ocean only) are computed here with the same grid/radius/common-ocean mask as
mwr_ensmean.  Only 2-D slices are read: OM_TMP[0,0] and HFX[0].
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_ocean
import plot_rmse

CACHE_VERSION = "mwr_pathway_v1"
BASE_TIME = datetime(2018, 9, 10, 0, 0)
CYCLE_HOURS = (0, 3, 6)
FORECAST_START = "2018-09-10_00:30:00"
FORECAST_END = "2018-09-10_09:00:00"
FORECAST_STEP_MINUTES = 30
LEADS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
FORECAST_LEADS = LEADS[1:]

WC_EXP = "oceanAssim0Run1"
SC_EXP = "oceanAssim1Run1"
COUPLINGS = (("WC", WC_EXP), ("SC", SC_EXP))
FILTERS = ("EAKF", "QCF_RHF")
GROUPS = tuple(
    (short, exp, filt)
    for short, exp in COUPLINGS
    for filt in FILTERS
)
VARIABLES = ("OM_TMP", "TSK", "HFX", "T2")
COMPUTED_VARIABLES = ("OM_TMP", "HFX")
OM_TMP_LAYER = 0
IDENTICAL_TOL = 1.0e-6
POINTS_TOL = 1.0e-6
EXPORT_FIG6_KEYS = ("x", "y", "nr", "prior", "analysis", "increment", "gain")

FIG6_FILENAMES = {0: "fig6_00.npz", 3: "fig6_03.npz", 6: "fig6_06.npz"}
FIG6_SUMMARY_COLUMNS = (
    "cycle", "filter", "npoints", "prior_rmse", "analysis_rmse",
    "mean_gain", "mean_increment", "rms_increment", "alignment",
    "penalty", "improved_fraction", "overshoot_fraction",
)
FIG7_COLUMNS = (
    "cycle", "lead", "coupling", "filter", "variable",
    "rmse", "npoints", "n_members",
)

# 08:30 exclusions for the new variables.  TSK/T2 exclusions live in the
# prior mwr_ensmean CSVs (TSK: 033; T2: 033, 048).  Both 033 and 048 have
# fully masked OM_TMP[0,0] at 08:30.  HFX has no rule exclusions there: all
# 50 members (including 033 and 048) are kept when finite; 048 is inspected
# for non-finite HFX on ocean points.
RULE_EXCLUSIONS = {
    "OM_TMP": {datetime(2018, 9, 10, 8, 30): ("033", "048")},
    "HFX": {},
}
HFX_INSPECT_AT = {datetime(2018, 9, 10, 8, 30): ("048",)}
ENS_CSV_NAMES = {"T2": "t2_rmse_timeseries.csv", "TSK": "tsk_rmse_timeseries.csv"}


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def forecast_times() -> list[datetime]:
    return plot_rmse.build_times(
        FORECAST_START, FORECAST_END, FORECAST_STEP_MINUTES)


def valid_times() -> list[datetime]:
    times = set(forecast_times())
    times.update(cycle_time(h) for h in CYCLE_HOURS)
    return sorted(times)


def cycle_time(hour: int) -> datetime:
    return BASE_TIME + timedelta(hours=int(hour))


def cycle_tag(hour: int) -> str:
    return cycle_time(hour).strftime("%d_%H_%M")


def is_forecast_time(t: datetime) -> bool:
    if t < BASE_TIME + timedelta(minutes=30) or t > BASE_TIME + timedelta(hours=9):
        return False
    if t.second or t.microsecond:
        return False
    minutes = (t - BASE_TIME).total_seconds() / 60.0
    return minutes % FORECAST_STEP_MINUTES == 0.0


def analysis_cycle_hour(t: datetime) -> int | None:
    if t.second or t.microsecond:
        return None
    if t.date() != BASE_TIME.date() or t.minute != 0:
        return None
    if t.hour in CYCLE_HOURS:
        return int(t.hour)
    return None


def forecast_cycle_lead(t: datetime) -> tuple[int, float]:
    """Return (cycle hour, lead hours) for a forecast valid time.

    03/06/09 UTC belong to the forecast launched at the preceding cycle
    (lead 3 h), while 03:30/06:30 belong to the new cycle at lead 0.5 h.
    """
    if not is_forecast_time(t):
        raise ValueError(f"Not a forecast time: {plot_rmse.wrf_time_name(t)}")
    seconds = (t - BASE_TIME).total_seconds()
    idx = int(math.floor((seconds - 1.0e-6) / (3.0 * 3600.0)))
    cycle_hour = idx * 3
    lead = (t - cycle_time(cycle_hour)).total_seconds() / 3600.0
    return cycle_hour, lead


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def analysis_path(root: Path, exp: str, filt: str, cycle_hour: int,
                  member: str) -> Path:
    return (Path(root) / exp / filt / "analysis" / cycle_tag(cycle_hour)
            / f"analysis_d02.mem{member}")


def _member_path(root: Path, exp: str, filt: str, member: str,
                 t: datetime) -> Path:
    return plot_rmse.member_file(Path(root), exp, filt, member, t)


def _nr_path(root: Path, t: datetime) -> Path:
    return plot_rmse.nr_file(Path(root), t)


def _excluded_for(var: str, t: datetime, members: list[str]) -> set[str]:
    if var in ("TSK", "T2"):
        table = mwr_cache.EXCLUSIONS.get(var, {})
        excluded = set(table.get(t, ()))
    else:
        excluded = set(RULE_EXCLUSIONS.get(var, {}).get(t, ()))
    return {m for m in excluded if m in set(members)}


def _active_members(var: str, t: datetime, members: list[str]) -> list[str]:
    excluded = _excluded_for(var, t, members)
    return [m for m in members if m not in excluded]


def _forecast_union_members(t: datetime, members: list[str]) -> list[str]:
    active = set()
    for var in ("TSK", "OM_TMP", "HFX"):
        active.update(_active_members(var, t, members))
    return [m for m in members if m in active]


def _optional_nc_mask_paths(root: Path, t: datetime,
                            members: list[str]) -> list[Path]:
    """LANDMASK files for non-pathway (NC) groups when a full group exists.

    They are included in the common ocean mask when available, matching the
    six-group support used by mwr_ensmean.  If the NC group is absent (e.g. a
    WC/SC-only tree), it is skipped without error.
    """
    pathway_exps = {exp for _, exp in COUPLINGS}
    paths: list[Path] = []
    for exp, filt in mwr_cache.GROUPS:
        if exp in pathway_exps:
            continue
        active = _active_members("TSK", t, members)
        group = [_member_path(root, exp, filt, m, t) for m in active]
        if group and all(p.is_file() for p in group):
            paths.extend(group)
    return paths


# ---------------------------------------------------------------------------
# NetCDF readers (2-D slices only; OM_TMP is read as [0, 0])
# ---------------------------------------------------------------------------

def _open_nc(path: Path):
    return Dataset(str(path), "r")


def _decode_first_time(nc, path: Path) -> str:
    if "Times" not in nc.variables:
        raise ValueError(f"{path}: missing Times variable")
    raw = np.asarray(nc.variables["Times"][:])
    if raw.ndim == 0:
        record = raw
    elif raw.ndim == 1:
        record = raw
    else:
        record = raw[0]
    if np.ndim(record) == 0:
        item = np.asarray(record).item()
        if isinstance(item, (bytes, np.bytes_)):
            text = item.decode("utf-8", errors="replace")
        else:
            text = str(item)
    else:
        parts = []
        for item in np.asarray(record).ravel().tolist():
            if isinstance(item, (bytes, np.bytes_)):
                parts.append(item.decode("utf-8", errors="replace"))
            else:
                parts.append(str(item))
        text = "".join(parts)
    return text.strip()


def _check_time(nc, path: Path, expected: str) -> None:
    found = _decode_first_time(nc, path)
    if found != expected:
        raise ValueError(
            f"{path}: Times mismatch: found {found!r}, expected {expected!r}")


def _var_units(var, path: Path, name: str) -> str | None:
    try:
        attrs = var.ncattrs()
    except Exception:
        attrs = []
    if "units" in attrs:
        return str(var.getncattr("units"))
    if hasattr(var, "units"):
        return str(var.units)
    return None


def _check_units(var, path: Path, name: str) -> None:
    if name not in ("OM_TMP", "TSK", "T2", "HFX"):
        return
    units = _var_units(var, path, name)
    if units is None:
        raise ValueError(f"{path}: {name} missing units attribute")
    norm = " ".join(units.strip().lower().split())
    if name in ("OM_TMP", "TSK", "T2"):
        if norm not in ("k", "kelvin"):
            raise ValueError(
                f"{path}: unsupported {name} units {units!r}; expected K")
    elif name == "HFX":
        allowed = {"w m-2", "w m**-2", "w m^-2", "w/m2", "wm-2"}
        if norm not in allowed:
            raise ValueError(
                f"{path}: unsupported HFX units {units!r}; expected W m-2")


def _read_2d_slice(nc, path: Path, name: str) -> np.ndarray:
    if name not in nc.variables:
        raise KeyError(f"Missing variable {name}: {path}")
    var = nc.variables[name]
    shape = tuple(int(x) for x in var.shape)
    if name == "OM_TMP":
        if len(shape) != 4:
            raise ValueError(
                f"{path}: OM_TMP expected (Time, ocean_layer, y, x), "
                f"got dims {getattr(var, 'dimensions', shape)} shape {shape}")
        raw = var[0, OM_TMP_LAYER]
    else:
        if len(shape) == 2:
            raw = var[:]
        elif len(shape) >= 3:
            raw = var[0]
        else:
            raise ValueError(f"{path}: {name} has unsupported shape {shape}")
    arr = np.ma.asarray(raw, dtype=np.float64)
    out = np.asarray(np.ma.filled(arr, np.nan), dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(
            f"{path}: {name} expected 2-D slice, got shape {out.shape}")
    return out


def read_fields_from_path(path: Path, expected_time: str,
                          variables: list[str],
                          geometry: tuple[np.ndarray, np.ndarray] | None = None
                          ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file: {path}")
    with _open_nc(path) as nc:
        _check_time(nc, path, expected_time)
        lats = _read_2d_slice(nc, path, "XLAT")
        lons = _read_2d_slice(nc, path, "XLONG")
        if lats.shape != lons.shape:
            raise ValueError(
                f"{path}: XLAT/XLONG shape mismatch {lats.shape} vs {lons.shape}")
        if not (np.isfinite(lats).all() and np.isfinite(lons).all()):
            raise ValueError(f"Non-finite geometry in {path}")
        if geometry is None:
            ref_lats, ref_lons = lats, lons
        else:
            ref_lats, ref_lons = geometry
            err = mwr_cache._geometry_error(
                path, expected_time, ref_lats.shape, lats, lons,
                ref_lats, ref_lons)
            if err:
                raise ValueError(err)
        fields: dict[str, np.ndarray] = {}
        for name in variables:
            if name not in nc.variables:
                raise KeyError(f"Missing variable {name}: {path}")
            _check_units(nc.variables[name], path, name)
            arr = _read_2d_slice(nc, path, name)
            if arr.shape != lats.shape:
                raise ValueError(
                    f"{path}: {name} shape {arr.shape} != grid {lats.shape}")
            fields[name] = arr
    return lats, lons, fields


# ---------------------------------------------------------------------------
# Ens-dir cached T2/TSK scores
# ---------------------------------------------------------------------------

def load_ens_scores(ens_dir: Path, times: list[datetime] | None = None,
                    groups: tuple | None = None) -> dict:
    ens_dir = Path(ens_dir)
    times = forecast_times() if times is None else list(times)
    groups = GROUPS if groups is None else tuple(groups)
    time_names = [plot_rmse.wrf_time_name(t) for t in times]
    expected = {
        (tname, exp, filt)
        for tname in time_names
        for _, exp, filt in groups
    }
    result: dict = {tname: {} for tname in time_names}
    required = (
        "time", "experiment", "filter", "center_lat", "center_lon",
        "center_pressure", "n_members", "mean_points", "rmse_k",
    )
    for var in ("T2", "TSK"):
        path = ens_dir / ENS_CSV_NAMES[var]
        if not path.is_file():
            raise FileNotFoundError(f"Missing ens-dir CSV: {path}")
        seen: dict[tuple[str, str, str], dict] = {}
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            missing = [c for c in required if c not in fields]
            if missing:
                raise ValueError(f"{path}: missing CSV columns {missing}")
            for rownum, row in enumerate(reader, start=2):
                tname = (row.get("time") or "").strip()
                exp = (row.get("experiment") or "").strip()
                filt = (row.get("filter") or "").strip()
                key = (tname, exp, filt)
                if key not in expected:
                    continue
                if key in seen:
                    raise ValueError(
                        f"{path}: duplicate row for {tname} {exp}/{filt}")
                rec = {}
                for col in ("rmse_k", "mean_points", "center_lat",
                            "center_lon", "center_pressure", "n_members"):
                    raw = row.get(col)
                    try:
                        value = float(raw)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"{path}: row {rownum}: invalid {col}={raw!r}") from exc
                    if not np.isfinite(value):
                        raise ValueError(
                            f"{path}: row {rownum}: non-finite {col}={raw!r}")
                    rec[col] = value
                nm = rec["n_members"]
                if not nm.is_integer() or nm < 1:
                    raise ValueError(
                        f"{path}: row {rownum}: invalid n_members={nm!r}")
                seen[key] = {
                    "rmse": rec["rmse_k"],
                    "mean_points": rec["mean_points"],
                    "n_members": int(nm),
                    "center": [rec["center_lat"], rec["center_lon"],
                               rec["center_pressure"]],
                    "excluded_members": (row.get("excluded_members") or "").strip(),
                }
        missing_keys = expected - set(seen)
        if missing_keys:
            sample = sorted(missing_keys)[:3]
            raise ValueError(
                f"{path}: missing {len(missing_keys)} expected rows, e.g. {sample}")
        for tname in time_names:
            for _, exp, filt in groups:
                result[tname].setdefault((exp, filt), {})[var] = seen[
                    (tname, exp, filt)]
    return result


# ---------------------------------------------------------------------------
# Signatures and per-time cache
# ---------------------------------------------------------------------------

def input_paths_for_time(root: Path, t: datetime, ens_dir: Path,
                         members: list[str]) -> list[Path]:
    root = Path(root)
    ens_dir = Path(ens_dir)
    paths: list[Path] = [_nr_path(root, t)]
    if is_forecast_time(t):
        active = _forecast_union_members(t, members)
        for _, exp, filt in GROUPS:
            for member in active:
                paths.append(_member_path(root, exp, filt, member, t))
        paths.extend(_optional_nc_mask_paths(root, t, members))
    hour = analysis_cycle_hour(t)
    if hour is not None:
        for exp in (WC_EXP, SC_EXP):
            for filt in FILTERS:
                for member in members:
                    paths.append(analysis_path(root, exp, filt, hour, member))
        if hour > 0:
            for exp in (WC_EXP, SC_EXP):
                for filt in FILTERS:
                    for member in members:
                        paths.append(_member_path(root, exp, filt, member, t))
    paths.extend(ens_dir / ENS_CSV_NAMES[var] for var in ("T2", "TSK"))
    unique: dict[str, Path] = {}
    for path in paths:
        unique[str(Path(path).resolve())] = Path(path)
    return [unique[key] for key in sorted(unique)]


def input_signature(root: Path, t: datetime, ens_dir: Path,
                    members: list[str]) -> list[list]:
    return mwr_cache._file_signature(
        input_paths_for_time(root, t, ens_dir, members))


def cache_filename(t: datetime) -> str:
    return f"{t.strftime('%H%M')}.npz"


def _cache_meta(arrays: dict) -> dict:
    return json.loads(mwr_cache._scalar_str(arrays["metadata"]))


def _load_cache_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {key: np.asarray(z[key]) for key in z.files}


def _cache_is_valid(path: Path, t: datetime, tname: str, members: list[str],
                    signature: list[list], has_forecast: bool,
                    has_cycle: bool, cycle_hour: int | None) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        arrays = _load_cache_arrays(path)
        if "time" not in arrays or "metadata" not in arrays:
            return False
        if mwr_cache._scalar_str(arrays["time"]) != tname:
            return False
        meta = json.loads(mwr_cache._scalar_str(arrays["metadata"]))
    except Exception:
        return False
    if meta.get("cache_version") != CACHE_VERSION:
        return False
    if meta.get("time") != tname:
        return False
    if meta.get("members") != list(members):
        return False
    if meta.get("groups") != [list(g) for g in GROUPS]:
        return False
    if meta.get("inputs") != signature:
        return False
    if bool(meta.get("has_forecast")) != bool(has_forecast):
        return False
    if bool(meta.get("has_cycle")) != bool(has_cycle):
        return False
    if meta.get("cycle_hour") != cycle_hour:
        return False
    expected_rules = {
        "OM_TMP": sorted(_excluded_for("OM_TMP", t, members)),
        "HFX": sorted(_excluded_for("HFX", t, members)),
    }
    stored_rules = meta.get("rule_exclusions")
    if stored_rules is None:
        # Pre-rule-metadata caches are reusable only when no rule applies.
        if any(expected_rules.values()):
            return False
    elif stored_rules != expected_rules:
        return False
    center = meta.get("center")
    if not isinstance(center, list) or len(center) != 3:
        return False
    if not all(np.isfinite(float(x)) for x in center):
        return False
    n_groups = len(GROUPS)
    n_vars = len(VARIABLES)
    if has_forecast:
        for key, shape in (
            ("f_rmse", (n_groups, n_vars)),
            ("f_npoints", (n_groups, n_vars)),
            ("f_nmembers", (n_groups, n_vars)),
        ):
            if key not in arrays or arrays[key].shape != shape:
                return False
        if not np.isfinite(arrays["f_rmse"]).all():
            return False
    if has_cycle:
        if not isinstance(meta.get("fig6_summary"), list):
            return False
        if len(meta["fig6_summary"]) != len(FILTERS):
            return False
        for key in ("c_x", "c_y", "c_nr"):
            if key not in arrays:
                return False
        shape = arrays["c_x"].shape
        if len(shape) != 2 or arrays["c_y"].shape != shape or arrays["c_nr"].shape != shape:
            return False
        for key in ("c_prior", "c_analysis", "c_increment", "c_gain"):
            if key not in arrays or arrays[key].shape != (len(FILTERS),) + shape:
                return False
        for key in ("c_wc_rmse", "c_wc_npoints", "c_wc_nmembers"):
            if key not in arrays or arrays[key].shape != (len(FILTERS),):
                return False
    return True


# ---------------------------------------------------------------------------
# Forecast-time computation (Fig7)
# ---------------------------------------------------------------------------

def _ensmean_rmse(mean_field: np.ndarray, nr_field: np.ndarray,
                  mask: np.ndarray) -> float:
    diff = np.asarray(mean_field[mask], dtype=np.float64) - np.asarray(
        nr_field[mask], dtype=np.float64)
    if diff.size == 0:
        raise ValueError("Empty mask for RMSE")
    diff = np.where(np.isfinite(diff), diff, np.nan)
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite values in RMSE computation")
    return float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))


def _inspect_hfx_candidates(root: Path, t: datetime, tname: str,
                            members: list[str],
                            interp_tsk, nrf: Path,
                            members_inspect: tuple[str, ...] | None = None
                            ) -> tuple[list[str], list[dict]]:
    """Inspect 08:30 candidate members for HFX invalids on ocean points."""
    candidates = members_inspect
    if candidates is None:
        candidates = HFX_INSPECT_AT.get(t, ())
    candidates = [m for m in candidates if m in set(members)]
    if not candidates:
        return [], []
    excluded_rule = _excluded_for("HFX", t, members)
    first_active = next((m for m in members if m not in excluded_rule), None)
    if first_active is None:
        raise ValueError(f"No active members left at {tname}")
    first_path = _member_path(root, WC_EXP, FILTERS[0], first_active, t)
    lats, lons, _ = read_fields_from_path(first_path, tname, [])
    clat, clon, _ = plot_rmse.read_nr_tc_center(nrf)
    dist = plot_rmse.latlon_distance_km(lats, lons, clat, clon)
    radius = dist <= plot_rmse.INNER_RADIUS_KM
    res = np.asarray(interp_tsk(lons, lats), dtype=np.float64)
    nr_on_tsk = res[..., 0]
    nr_ocean = mwr_ocean.nr_ocean_mask(nr_on_tsk, res[..., 1])
    ocean_base = radius & nr_ocean
    extra: list[str] = []
    reports: list[dict] = []
    for candidate in candidates:
        invalid_total = 0
        bad_paths: list[str] = []
        for _, exp, filt in GROUPS:
            path = _member_path(root, exp, filt, candidate, t)
            _, _, fields = read_fields_from_path(
                path, tname, ["LANDMASK", "HFX"], geometry=(lats, lons))
            lm = fields["LANDMASK"]
            hfx = fields["HFX"]
            ocean = np.isfinite(lm) & (lm == 0.0)
            bad = (~np.isfinite(hfx)) & ocean_base & ocean
            n = int(bad.sum())
            if n:
                invalid_total += n
                bad_paths.append(str(path))
        if invalid_total:
            extra.append(candidate)
            reports.append({
                "member": candidate, "n_invalid": invalid_total,
                "paths": bad_paths,
            })
    return extra, reports


def _forecast_mask_groups(root: Path, t: datetime,
                          members: list[str]) -> list[dict]:
    pathway_exps = {exp for _, exp in COUPLINGS}
    active_tsk = _active_members("TSK", t, members)
    infos: list[dict] = []
    for exp, filt in mwr_cache.GROUPS:
        is_pathway = (exp in pathway_exps and filt in FILTERS)
        if is_pathway:
            infos.append({"exp": exp, "filt": filt, "pathway": True,
                          "active_tsk": active_tsk})
        else:
            group_paths = [_member_path(root, exp, filt, m, t)
                           for m in active_tsk]
            if group_paths and all(p.is_file() for p in group_paths):
                infos.append({"exp": exp, "filt": filt, "pathway": False,
                              "active_tsk": active_tsk})
    return infos


def _compute_forecast_time(root: Path, t: datetime, tname: str,
                           members: list[str], ens_scores_t: dict,
                           interp_tsk, interp_t2, interp_om, interp_hfx,
                           nrf: Path) -> tuple[dict[str, np.ndarray], dict]:
    clat, clon, cpres = plot_rmse.read_nr_tc_center(nrf)
    if not all(np.isfinite([clat, clon, cpres])):
        raise ValueError(f"Non-finite NR center coordinates at {tname}: {nrf}")
    extra_hfx, inspect_reports = _inspect_hfx_candidates(
        root, t, tname, members, interp_tsk, nrf)
    if extra_hfx:
        for rep in inspect_reports:
            print(
                f"{tname}: excluding member {rep['member']} for HFX: "
                f"{rep['n_invalid']} non-finite values on ocean mask "
                f"({len(rep['paths'])} files)", flush=True)
    hfx_rule_excluded = _excluded_for("HFX", t, members)
    for m in sorted(hfx_rule_excluded):
        print(f"{tname}: excluding member {m} for HFX by rule", flush=True)
    for m in sorted(_excluded_for("OM_TMP", t, members)):
        print(f"{tname}: excluding member {m} for OM_TMP by rule", flush=True)
    hfx_active = [m for m in members
                  if m not in hfx_rule_excluded and m not in set(extra_hfx)]
    if not hfx_active:
        raise ValueError(f"No HFX members left at {tname} after exclusions")
    om_active = _active_members("OM_TMP", t, members)
    if not om_active:
        raise ValueError(f"No OM_TMP members left at {tname} after exclusions")
    tsk_active = _active_members("TSK", t, members)
    t2_active = _active_members("T2", t, members)

    n_groups = len(GROUPS)
    pathway_index = {
        (exp, filt): gi for gi, (_, exp, filt) in enumerate(GROUPS)
    }
    sums = {
        gi: {var: np.zeros((1, 1), dtype=np.float64)
             for var in COMPUTED_VARIABLES}
        for gi in range(n_groups)
    }
    counts = {
        gi: {var: 0 for var in COMPUTED_VARIABLES}
        for gi in range(n_groups)
    }
    geom_lats = geom_lons = None
    radius_mask = tsk_common = t2_base = nr_domain = None
    nr_on = {}
    bad_records: list[tuple[str, str, str, np.ndarray]] = []
    first_shape = None

    mask_infos = _forecast_mask_groups(root, t, members)
    # Pathway groups must always be present.
    present = {(info["exp"], info["filt"]) for info in mask_infos}
    for _, exp, filt in GROUPS:
        if (exp, filt) not in present:
            raise ValueError(
                f"Missing pathway group inputs for {tname}: {exp}/{filt}")

    for info in mask_infos:
        exp, filt = info["exp"], info["filt"]
        gi = pathway_index.get((exp, filt))
        is_pathway = info["pathway"]
        candidate_members = []
        if is_pathway:
            union = set(info["active_tsk"]) | set(om_active) | set(hfx_active)
            candidate_members = [m for m in members if m in union]
        else:
            candidate_members = list(info["active_tsk"])
        for member in candidate_members:
            path = _member_path(root, exp, filt, member, t)
            read_vars: list[str] = ["LANDMASK"]
            if is_pathway:
                if member in set(om_active):
                    read_vars.append("OM_TMP")
                if member in set(hfx_active):
                    read_vars.append("HFX")
            lats, lons, fields = read_fields_from_path(
                path, tname, read_vars,
                geometry=None if geom_lats is None else (geom_lats, geom_lons))
            if geom_lats is None:
                geom_lats, geom_lons = lats, lons
                first_shape = lats.shape
                dist_km = plot_rmse.latlon_distance_km(lats, lons, clat, clon)
                radius_mask = dist_km <= plot_rmse.INNER_RADIUS_KM
                if not radius_mask.any():
                    raise ValueError(
                        f"No grid points within {plot_rmse.INNER_RADIUS_KM:g} km "
                        f"at {tname}: {nrf}")
                res = np.asarray(interp_tsk(lons, lats), dtype=np.float64)
                if res.shape != lats.shape + (2,):
                    raise ValueError(
                        f"Unexpected NR TSK interpolation shape {res.shape} "
                        f"for {nrf}")
                nr_on_tsk = res[..., 0]
                nr_ocean = mwr_ocean.nr_ocean_mask(nr_on_tsk, res[..., 1])
                t2_on = np.asarray(interp_t2(lons, lats), dtype=np.float64)
                if t2_on.shape != lats.shape:
                    raise ValueError(
                        f"Unexpected NR T2 interpolation shape {t2_on.shape} "
                        f"for {nrf}")
                om_on = np.asarray(interp_om(lons, lats), dtype=np.float64)
                if om_on.shape != lats.shape:
                    raise ValueError(
                        f"Unexpected NR OM_TMP interpolation shape {om_on.shape} "
                        f"for {nrf}")
                hfx_on = np.asarray(interp_hfx(lons, lats), dtype=np.float64)
                if hfx_on.shape != lats.shape:
                    raise ValueError(
                        f"Unexpected NR HFX interpolation shape {hfx_on.shape} "
                        f"for {nrf}")
                nr_on = {"T2": t2_on, "OM_TMP": om_on, "HFX": hfx_on}
                t2_base = radius_mask & np.isfinite(t2_on)
                tsk_orig = radius_mask & np.isfinite(nr_on_tsk)
                if not t2_base.any():
                    raise ValueError(
                        f"No valid T2 grid points within "
                        f"{plot_rmse.INNER_RADIUS_KM:g} km: {nrf}")
                if not tsk_orig.any():
                    raise ValueError(
                        f"No valid TSK grid points within "
                        f"{plot_rmse.INNER_RADIUS_KM:g} km: {nrf}")
                nr_domain = radius_mask & nr_ocean
                tsk_common = tsk_orig & nr_ocean
                for g in range(n_groups):
                    for var in COMPUTED_VARIABLES:
                        sums[g][var] = np.zeros(lats.shape, dtype=np.float64)
            else:
                if geom_lats.shape != first_shape:
                    raise ValueError(f"Geometry shape changed at {tname}: {path}")
            lm = fields["LANDMASK"]
            if member in set(info["active_tsk"]):
                tsk_common &= np.isfinite(lm) & (lm == 0.0)
            if not is_pathway or gi is None:
                continue
            ocean = np.isfinite(lm) & (lm == 0.0)
            if "OM_TMP" in fields and member in set(om_active):
                vals = np.asarray(fields["OM_TMP"], dtype=np.float64)
                bad = (~np.isfinite(vals)) & nr_domain
                if bad.any():
                    bad_records.append((str(path), "OM_TMP", member, bad))
                sums[gi]["OM_TMP"] += np.where(np.isfinite(vals), vals, 0.0)
                counts[gi]["OM_TMP"] += 1
            if "HFX" in fields and member in set(hfx_active):
                vals = np.asarray(fields["HFX"], dtype=np.float64)
                bad = (~np.isfinite(vals)) & nr_domain
                if bad.any():
                    bad_records.append((str(path), "HFX", member, bad))
                sums[gi]["HFX"] += np.where(np.isfinite(vals), vals, 0.0)
                counts[gi]["HFX"] += 1

    if geom_lats is None:
        raise ValueError(f"No active member files at {tname}")
    n_common = int(tsk_common.sum())
    if n_common == 0:
        raise ValueError(f"No common ocean grid points at {tname}")
    for path_str, var, member, bad in bad_records:
        n_bad = int((bad & tsk_common).sum())
        if n_bad:
            raise ValueError(
                f"Unexpected non-finite {var} data at {n_bad} common ocean "
                f"grid points for member {member}: {path_str}")
    if not np.isfinite(nr_on["OM_TMP"][tsk_common]).all():
        raise ValueError(
            f"Non-finite NR OM_TMP on common ocean mask at {tname}: {nrf}")
    if not np.isfinite(nr_on["HFX"][tsk_common]).all():
        raise ValueError(
            f"Non-finite NR HFX on common ocean mask at {tname}: {nrf}")

    f_rmse = np.full((n_groups, len(VARIABLES)), np.nan, dtype=np.float64)
    f_npoints = np.zeros((n_groups, len(VARIABLES)), dtype=np.int64)
    f_nmembers = np.zeros((n_groups, len(VARIABLES)), dtype=np.int64)

    for gi, (_, exp, filt) in enumerate(GROUPS):
        for vi, var in enumerate(VARIABLES):
            if var in COMPUTED_VARIABLES:
                expected_count = len(om_active if var == "OM_TMP" else hfx_active)
                if counts[gi][var] != expected_count:
                    raise ValueError(
                        f"Member count mismatch for {var} {tname} "
                        f"{exp}/{filt}: computed {counts[gi][var]}, "
                        f"expected {expected_count}")
                mean_field = sums[gi][var] / float(counts[gi][var])
                if not np.isfinite(mean_field[tsk_common]).all():
                    raise ValueError(
                        f"Non-finite ensemble mean {var} at {tname} "
                        f"{exp}/{filt}")
                f_rmse[gi, vi] = _ensmean_rmse(
                    mean_field, nr_on[var], tsk_common)
                f_npoints[gi, vi] = n_common
                f_nmembers[gi, vi] = int(counts[gi][var])
            else:
                rec = ens_scores_t.get((exp, filt), {}).get(var)
                if rec is None:
                    raise ValueError(
                        f"Missing ens-dir cached {var} score for {tname} "
                        f"{exp}/{filt}")
                if not mwr_cache._centers_match(
                        [float(x) for x in rec["center"]],
                        [float(clat), float(clon), float(cpres)]):
                    raise ValueError(
                        f"Ens-dir CSV center mismatch for {var} {tname} "
                        f"{exp}/{filt}: {rec['center']} vs "
                        f"{[clat, clon, cpres]}")
                expected_nm = len(tsk_active if var == "TSK" else t2_active)
                if int(rec["n_members"]) != expected_nm:
                    raise ValueError(
                        f"Ens-dir CSV n_members mismatch for {var} {tname} "
                        f"{exp}/{filt}: cached {rec['n_members']}, "
                        f"expected {expected_nm}")
                expected_points = (
                    int(tsk_common.sum()) if var == "TSK"
                    else int(t2_base.sum()))
                if abs(float(rec["mean_points"]) - float(expected_points)) > POINTS_TOL:
                    label = "common ocean mask" if var == "TSK" else "all-surface mask"
                    raise ValueError(
                        f"Ens-dir CSV mean_points mismatch for {var} {tname} "
                        f"{exp}/{filt}: cached {rec['mean_points']!r} vs "
                        f"{expected_points} ({label})")
                f_rmse[gi, vi] = float(rec["rmse"])
                f_npoints[gi, vi] = expected_points
                f_nmembers[gi, vi] = int(rec["n_members"])
    report = {
        "om_excluded": sorted(_excluded_for("OM_TMP", t, members)),
        "hfx_excluded": sorted(hfx_rule_excluded | set(extra_hfx)),
        "hfx_extra_excluded": sorted(extra_hfx),
        "hfx_inspection": inspect_reports,
        "n_common_ocean": n_common,
        "n_t2_base": int(t2_base.sum()),
    }
    arrays = {
        "f_rmse": f_rmse,
        "f_npoints": f_npoints,
        "f_nmembers": f_nmembers,
    }
    return arrays, report


# ---------------------------------------------------------------------------
# Cycle analysis computation (Fig6 + lead-0 analysis OM_TMP)
# ---------------------------------------------------------------------------

def _bbox_indices(mask: np.ndarray) -> tuple[slice, slice]:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(
        int(cols[0]), int(cols[-1]) + 1)


def _compare_identical(a: np.ndarray, b: np.ndarray, mask: np.ndarray,
                       label: str) -> None:
    if not mask.any():
        return
    a_m = a[mask]
    b_m = b[mask]
    fa = np.isfinite(a_m)
    fb = np.isfinite(b_m)
    if not np.array_equal(fa, fb):
        raise ValueError(
            f"{label}: finite/non-finite pattern differs at "
            f"{int((fa != fb).sum())} points")
    if fa.any():
        diff = float(np.max(np.abs(a_m[fa] - b_m[fa])))
        if diff > IDENTICAL_TOL:
            raise ValueError(f"{label}: max|diff|={diff!r} > {IDENTICAL_TOL}")


def _compute_cycle_time(root: Path, t: datetime, hour: int, tname: str,
                        members: list[str], interp_tsk, interp_om,
                        clat: float, clon: float, nrf: Path
                        ) -> tuple[dict[str, np.ndarray], list[dict]]:
    geom_lats = geom_lons = None
    radius_mask = nr_domain = common_ocean = None
    nr_on_om = None
    x_native = y_native = None
    sums = {
        filt: {
            "prior": None, "analysis": None, "wc_analysis": None,
        }
        for filt in FILTERS
    }
    counts = {
        filt: {"prior": 0, "analysis": 0, "wc_analysis": 0}
        for filt in FILTERS
    }
    bad_records: list[tuple[str, str, np.ndarray]] = []

    for member in members:
        wc_analysis_om: dict[str, np.ndarray] = {}
        wc_analysis_ocean: dict[str, np.ndarray] = {}
        for filt in FILTERS:
            wc_an = analysis_path(root, WC_EXP, filt, hour, member)
            sc_an = analysis_path(root, SC_EXP, filt, hour, member)
            if hour == 0:
                wc_pr = wc_an
                sc_pr = wc_an
            else:
                wc_pr = _member_path(root, WC_EXP, filt, member, t)
                sc_pr = _member_path(root, SC_EXP, filt, member, t)
            role_paths: dict[Path, list[str]] = {}
            for role, path in (
                ("wc_analysis", wc_an), ("sc_analysis", sc_an),
                ("wc_prior", wc_pr), ("sc_prior", sc_pr),
            ):
                role_paths.setdefault(Path(path), []).append(role)
            role_om: dict[str, np.ndarray] = {}
            role_ocean: dict[str, np.ndarray] = {}
            for path, roles in role_paths.items():
                lats, lons, fields = read_fields_from_path(
                    path, tname, ["LANDMASK", "OM_TMP"],
                    geometry=None if geom_lats is None else (geom_lats, geom_lons))
                if geom_lats is None:
                    geom_lats, geom_lons = lats, lons
                    dist_km = plot_rmse.latlon_distance_km(
                        lats, lons, clat, clon)
                    radius_mask = dist_km <= plot_rmse.INNER_RADIUS_KM
                    if not radius_mask.any():
                        raise ValueError(
                            f"No grid points within "
                            f"{plot_rmse.INNER_RADIUS_KM:g} km at {tname}: {nrf}")
                    x_native, y_native = mwr_cache.relative_km(
                        lats, lons, clat, clon)
                    res = np.asarray(interp_tsk(lons, lats), dtype=np.float64)
                    if res.shape != lats.shape + (2,):
                        raise ValueError(
                            f"Unexpected NR TSK interpolation shape {res.shape} "
                            f"for {nrf}")
                    nr_ocean = mwr_ocean.nr_ocean_mask(res[..., 0], res[..., 1])
                    nr_on_om = np.asarray(interp_om(lons, lats), dtype=np.float64)
                    if nr_on_om.shape != lats.shape:
                        raise ValueError(
                            f"Unexpected NR OM_TMP interpolation shape "
                            f"{nr_on_om.shape} for {nrf}")
                    nr_domain = radius_mask & nr_ocean
                    if not nr_domain.any():
                        raise ValueError(
                            f"No NR ocean points within "
                            f"{plot_rmse.INNER_RADIUS_KM:g} km at {tname}: {nrf}")
                    if not np.isfinite(nr_on_om[nr_domain]).all():
                        raise ValueError(
                            f"Non-finite NR OM_TMP on NR ocean mask at {tname}: {nrf}")
                    common_ocean = nr_domain.copy()
                    for f in FILTERS:
                        for key in sums[f]:
                            sums[f][key] = np.zeros(lats.shape, dtype=np.float64)
                lm = fields["LANDMASK"]
                om = np.asarray(fields["OM_TMP"], dtype=np.float64)
                ocean = np.isfinite(lm) & (lm == 0.0)
                common_ocean &= ocean
                bad = (~np.isfinite(om)) & nr_domain
                if bad.any():
                    bad_records.append((str(path), member, bad))
                for role in roles:
                    role_om[role] = om
                    role_ocean[role] = ocean
            # accumulate + validate within filter
            for role, key in (
                ("sc_prior", "prior"), ("sc_analysis", "analysis"),
                ("wc_analysis", "wc_analysis"),
            ):
                if role not in role_om:
                    raise ValueError(
                        f"Missing role {role} for {tname} {filt} member {member}")
                vals = np.asarray(role_om[role], dtype=np.float64)
                sums[filt][key] += np.where(np.isfinite(vals), vals, 0.0)
                counts[filt][key] += 1
            if hour > 0:
                compare_mask = (
                    nr_domain & role_ocean["wc_analysis"] & role_ocean["wc_prior"])
                _compare_identical(
                    role_om["wc_analysis"], role_om["wc_prior"], compare_mask,
                    f"WC analysis vs preceding WC prior OM_TMP at {tname} "
                    f"{filt} member {member}")
            wc_analysis_om[filt] = role_om["wc_analysis"]
            wc_analysis_ocean[filt] = role_ocean["wc_analysis"]
        if hour == 0:
            compare_mask = (
                nr_domain & wc_analysis_ocean[FILTERS[0]]
                & wc_analysis_ocean[FILTERS[1]])
            _compare_identical(
                wc_analysis_om[FILTERS[0]], wc_analysis_om[FILTERS[1]],
                compare_mask,
                f"WC analysis OM_TMP between EAKF and QCF_RHF at {tname} "
                f"member {member}")

    if geom_lats is None:
        raise ValueError(f"No analysis/prior files at {tname}")
    n_common = int(common_ocean.sum())
    if n_common == 0:
        raise ValueError(f"No common ocean OM_TMP grid points at {tname}")
    for path_str, member, bad in bad_records:
        n_bad = int((bad & common_ocean).sum())
        if n_bad:
            raise ValueError(
                f"Unexpected non-finite OM_TMP data at {n_bad} common ocean "
                f"grid points for member {member}: {path_str}")
    if not np.isfinite(nr_on_om[common_ocean]).all():
        raise ValueError(
            f"Non-finite NR OM_TMP on common ocean mask at {tname}: {nrf}")

    n_members = len(members)
    for filt in FILTERS:
        for role in ("prior", "analysis", "wc_analysis"):
            if counts[filt][role] != n_members:
                raise ValueError(
                    f"Member count mismatch for {tname} {filt} {role}: "
                    f"computed {counts[filt][role]}, expected {n_members}")

    nr_d = nr_on_om[common_ocean]
    yslice, xslice = _bbox_indices(radius_mask)
    x_crop = np.asarray(x_native[yslice, xslice], dtype=np.float64)
    y_crop = np.asarray(y_native[yslice, xslice], dtype=np.float64)
    nr_crop = np.where(common_ocean, nr_on_om, np.nan)[yslice, xslice]
    prior_crop = []
    analysis_crop = []
    increment_crop = []
    gain_crop = []
    summary_rows: list[dict] = []
    wc_rmse = np.zeros(len(FILTERS), dtype=np.float64)
    wc_npoints = np.zeros(len(FILTERS), dtype=np.int64)
    wc_nmembers = np.zeros(len(FILTERS), dtype=np.int64)
    for fi, filt in enumerate(FILTERS):
        prior_mean = sums[filt]["prior"] / float(n_members)
        analysis_mean = sums[filt]["analysis"] / float(n_members)
        wc_mean = sums[filt]["wc_analysis"] / float(n_members)
        for label, mean in (("prior", prior_mean),
                            ("analysis", analysis_mean),
                            ("wc_analysis", wc_mean)):
            if not np.isfinite(mean[common_ocean]).all():
                raise ValueError(
                    f"Non-finite {label} OM_TMP ensemble mean on common ocean "
                    f"mask at {tname} {filt}")
        pr = prior_mean[common_ocean]
        an = analysis_mean[common_ocean]
        inc = an - pr
        gain = (pr - nr_d) ** 2 - (an - nr_d) ** 2
        aligned = 2.0 * (nr_d - pr) * inc
        summary_rows.append({
            "cycle": int(hour),
            "filter": filt,
            "npoints": int(n_common),
            "prior_rmse": float(np.sqrt(np.mean((pr - nr_d) ** 2))),
            "analysis_rmse": float(np.sqrt(np.mean((an - nr_d) ** 2))),
            "mean_gain": float(np.mean(gain)),
            "mean_increment": float(np.mean(inc)),
            "rms_increment": float(np.sqrt(np.mean(inc ** 2))),
            "alignment": float(np.mean(aligned)),
            "penalty": float(np.mean(inc ** 2)),
            "improved_fraction": float(np.mean(gain > 0.0)),
            "overshoot_fraction": float(np.mean((aligned > 0.0) & (gain < 0.0))),
        })
        wc_rmse[fi] = float(np.sqrt(np.mean((wc_mean[common_ocean] - nr_d) ** 2)))
        wc_npoints[fi] = n_common
        wc_nmembers[fi] = n_members
        prior_full = np.where(common_ocean, prior_mean, np.nan)
        analysis_full = np.where(common_ocean, analysis_mean, np.nan)
        inc_full = np.where(common_ocean, analysis_mean - prior_mean, np.nan)
        gain_full = np.where(
            common_ocean,
            (prior_mean - nr_on_om) ** 2 - (analysis_mean - nr_on_om) ** 2,
            np.nan)
        prior_crop.append(prior_full[yslice, xslice])
        analysis_crop.append(analysis_full[yslice, xslice])
        increment_crop.append(inc_full[yslice, xslice])
        gain_crop.append(gain_full[yslice, xslice])

    arrays = {
        "c_x": x_crop,
        "c_y": y_crop,
        "c_nr": np.asarray(nr_crop, dtype=np.float64),
        "c_prior": np.stack(prior_crop, axis=0).astype(np.float64),
        "c_analysis": np.stack(analysis_crop, axis=0).astype(np.float64),
        "c_increment": np.stack(increment_crop, axis=0).astype(np.float64),
        "c_gain": np.stack(gain_crop, axis=0).astype(np.float64),
        "c_wc_rmse": wc_rmse,
        "c_wc_npoints": wc_npoints,
        "c_wc_nmembers": wc_nmembers,
    }
    return arrays, summary_rows


# ---------------------------------------------------------------------------
# Per-time processing
# ---------------------------------------------------------------------------

def process_time(root: Path, t: datetime, ens_dir: Path, cache_dir: Path,
                 members: list[str], ens_scores: dict | None = None) -> dict:
    root = Path(root)
    ens_dir = Path(ens_dir)
    cache_dir = Path(cache_dir)
    members = list(members)
    tname = plot_rmse.wrf_time_name(t)
    has_forecast = is_forecast_time(t)
    hour = analysis_cycle_hour(t)
    has_cycle = hour is not None
    if not has_forecast and not has_cycle:
        raise ValueError(f"Unsupported time: {tname}")
    signature = input_signature(root, t, ens_dir, members)
    cache_path = cache_dir / cache_filename(t)
    if _cache_is_valid(cache_path, t, tname, members, signature,
                       has_forecast, has_cycle, hour):
        return {"time": tname, "status": "hit"}

    meta = {
        "cache_version": CACHE_VERSION,
        "time": tname,
        "members": members,
        "groups": [list(g) for g in GROUPS],
        "inputs": signature,
        "has_forecast": has_forecast,
        "has_cycle": has_cycle,
        "cycle_hour": hour,
        "radius_km": plot_rmse.INNER_RADIUS_KM,
        "rule_exclusions": {
            "OM_TMP": sorted(_excluded_for("OM_TMP", t, members)),
            "HFX": sorted(_excluded_for("HFX", t, members)),
        },
    }
    arrays: dict[str, np.ndarray] = {"time": np.array(tname)}
    nrf = _nr_path(root, t)
    nr_vars = ["TSK", "LANDMASK", "OM_TMP"]
    if has_forecast:
        nr_vars.extend(["T2", "HFX"])
    nr_lats, nr_lons, nr_fields = read_fields_from_path(
        nrf, tname, list(dict.fromkeys(nr_vars)))
    for var in ("TSK", "LANDMASK", "OM_TMP"):
        if nr_fields[var].shape != nr_lats.shape:
            raise ValueError(
                f"NR {var} shape {nr_fields[var].shape} != XLAT shape "
                f"{nr_lats.shape}: {nrf}")
    clat, clon, cpres = plot_rmse.read_nr_tc_center(nrf)
    if not all(np.isfinite([clat, clon, cpres])):
        raise ValueError(f"Non-finite NR center coordinates at {tname}: {nrf}")
    meta["center"] = [float(clat), float(clon), float(cpres)]
    interp_tsk = mwr_ocean._nr_tsk_land_interpolator(
        nr_lats, nr_lons, nr_fields["TSK"], nr_fields["LANDMASK"],
        clat, clon, nrf)
    interp_om = plot_rmse._nr_interpolator(
        nr_lats, nr_lons, nr_fields["OM_TMP"], clat, clon, "OM_TMP", nrf)

    if has_forecast:
        interp_t2 = plot_rmse._nr_interpolator(
            nr_lats, nr_lons, nr_fields["T2"], clat, clon, "T2", nrf)
        interp_hfx = plot_rmse._nr_interpolator(
            nr_lats, nr_lons, nr_fields["HFX"], clat, clon, "HFX", nrf)
        scores = ens_scores if ens_scores is not None else {}
        f_arrays, report = _compute_forecast_time(
            root, t, tname, members, scores, interp_tsk, interp_t2,
            interp_om, interp_hfx, nrf)
        arrays.update(f_arrays)
        meta["forecast_report"] = report
    if has_cycle:
        c_arrays, summary_rows = _compute_cycle_time(
            root, t, hour, tname, members, interp_tsk, interp_om,
            clat, clon, nrf)
        arrays.update(c_arrays)
        meta["fig6_summary"] = summary_rows
    arrays["metadata"] = np.array(json.dumps(
        meta, sort_keys=True, separators=(",", ":")))
    mwr_cache.save_cache_atomic(cache_path, arrays)
    return {"time": tname, "status": "computed"}


def process_job(job: tuple) -> dict:
    return process_time(*job)


# ---------------------------------------------------------------------------
# Output assembly
# ---------------------------------------------------------------------------

def _write_dataframe_atomic(df: pd.DataFrame, path: Path) -> None:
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


def write_outputs(cache_dir: Path, out_dir: Path) -> list[Path]:
    cache_dir = Path(cache_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    cycle_caches: dict[int, tuple[dict, dict]] = {}
    fig6_rows: list[dict] = []
    for hour in CYCLE_HOURS:
        t = cycle_time(hour)
        arrays = _load_cache_arrays(cache_dir / cache_filename(t))
        meta = _cache_meta(arrays)
        if meta.get("cache_version") != CACHE_VERSION or not meta.get("has_cycle"):
            raise ValueError(f"Invalid cycle cache for {plot_rmse.wrf_time_name(t)}")
        cycle_caches[hour] = (arrays, meta)
        rows = meta.get("fig6_summary")
        if not isinstance(rows, list) or len(rows) != len(FILTERS):
            raise ValueError(f"Invalid fig6 summary metadata at cycle {hour}")
        fig6_rows.extend(rows)
        npz_path = out_dir / FIG6_FILENAMES[hour]
        export = {
            "x": np.asarray(arrays["c_x"], dtype=np.float64),
            "y": np.asarray(arrays["c_y"], dtype=np.float64),
            "nr": np.asarray(arrays["c_nr"], dtype=np.float64),
            "prior": np.asarray(arrays["c_prior"], dtype=np.float64),
            "analysis": np.asarray(arrays["c_analysis"], dtype=np.float64),
            "increment": np.asarray(arrays["c_increment"], dtype=np.float64),
            "gain": np.asarray(arrays["c_gain"], dtype=np.float64),
        }
        mwr_cache.save_cache_atomic(npz_path, export)
        saved.append(npz_path)

    fig6_df = pd.DataFrame.from_records(
        fig6_rows, columns=list(FIG6_SUMMARY_COLUMNS))
    fig6_csv = out_dir / "fig6_summary.csv"
    _write_dataframe_atomic(fig6_df, fig6_csv)
    saved.append(fig6_csv)

    rows: list[dict] = []
    group_index = {
        (coupling, filt): gi
        for gi, (coupling, _, filt) in enumerate(GROUPS)
    }
    for hour in CYCLE_HOURS:
        c_arrays, c_meta = cycle_caches[hour]
        summary_by_filter = {
            row["filter"]: row for row in c_meta["fig6_summary"]
        }
        for lead in LEADS:
            if lead == 0.0:
                for coupling, _ in COUPLINGS:
                    for fi, filt in enumerate(FILTERS):
                        if coupling == "WC":
                            rmse = float(c_arrays["c_wc_rmse"][fi])
                            npoints = int(c_arrays["c_wc_npoints"][fi])
                            nmembers = int(c_arrays["c_wc_nmembers"][fi])
                        else:
                            row = summary_by_filter[filt]
                            rmse = float(row["analysis_rmse"])
                            npoints = int(row["npoints"])
                            nmembers = len(c_meta["members"])
                        rows.append({
                            "cycle": int(hour),
                            "lead": float(lead),
                            "coupling": coupling,
                            "filter": filt,
                            "variable": "OM_TMP",
                            "rmse": rmse,
                            "npoints": npoints,
                            "n_members": nmembers,
                        })
                continue
            t = cycle_time(hour) + timedelta(hours=float(lead))
            arrays = _load_cache_arrays(cache_dir / cache_filename(t))
            meta = _cache_meta(arrays)
            if meta.get("cache_version") != CACHE_VERSION or not meta.get("has_forecast"):
                raise ValueError(
                    f"Invalid forecast cache for {plot_rmse.wrf_time_name(t)}")
            f_rmse = np.asarray(arrays["f_rmse"], dtype=np.float64)
            f_npoints = np.asarray(arrays["f_npoints"], dtype=np.int64)
            f_nmembers = np.asarray(arrays["f_nmembers"], dtype=np.int64)
            for coupling, _ in COUPLINGS:
                for filt in FILTERS:
                    gi = group_index[(coupling, filt)]
                    for vi, variable in enumerate(VARIABLES):
                        rows.append({
                            "cycle": int(hour),
                            "lead": float(lead),
                            "coupling": coupling,
                            "filter": filt,
                            "variable": variable,
                            "rmse": float(f_rmse[gi, vi]),
                            "npoints": int(f_npoints[gi, vi]),
                            "n_members": int(f_nmembers[gi, vi]),
                        })
    fig7_df = pd.DataFrame.from_records(rows, columns=list(FIG7_COLUMNS))
    fig7_csv = out_dir / "fig7_series.csv"
    _write_dataframe_atomic(fig7_df, fig7_csv)
    saved.append(fig7_csv)
    return saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--ens-dir", type=Path, required=True,
                        help="Prior mwr_ensmean output dir with "
                             "t2_rmse_timeseries.csv and tsk_rmse_timeseries.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    root = Path(args.root)
    ens_dir = Path(args.ens_dir)
    out_dir = Path(args.out_dir)
    out_res = out_dir.resolve()
    for label, path in (("root", root), ("ens-dir", ens_dir)):
        if out_res == path.resolve():
            parser.error(f"--out-dir must be separate from --{label}")
    if not ens_dir.is_dir():
        parser.error(f"--ens-dir is not a directory: {ens_dir}")

    members = list(plot_rmse.MEMBERS)
    times = valid_times()
    ftimes = forecast_times()
    ens_scores = load_ens_scores(ens_dir, ftimes, GROUPS)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in times:
        tname = plot_rmse.wrf_time_name(t)
        scores_t = ens_scores.get(tname, {}) if is_forecast_time(t) else {}
        jobs.append((root, t, ens_dir, cache_dir, tuple(members), scores_t))
    if args.workers == 1:
        for i, (t, job) in enumerate(zip(times, jobs), start=1):
            tname = plot_rmse.wrf_time_name(t)
            print(f"Processing {tname} ({i}/{len(times)})", flush=True)
            res = process_job(job)
            print(f"Done {tname} ({i}/{len(times)}): {res['status']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, (t, res) in enumerate(
                    zip(times, executor.map(process_job, jobs)), start=1):
                tname = plot_rmse.wrf_time_name(t)
                print(f"Done {tname} ({i}/{len(times)}): {res['status']}",
                      flush=True)
    for path in write_outputs(cache_dir, out_dir):
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
