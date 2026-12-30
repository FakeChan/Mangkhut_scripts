#!/usr/bin/env python3
"""Common-ocean-mask TSK workflow on top of mwr_cache_v2 T2/TSK caches."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import plot_mwr
import plot_rmse

OCEAN_CACHE_VERSION = "mwr_ocean_v1"
LAND_EPS = 1e-9
MEAN_POINTS_TOL = 1e-6
OCEAN_LABEL = "TSK (ocean)"
TSK_CSV = "tsk_rmse_timeseries.csv"
T2_CSV = "t2_rmse_timeseries.csv"
AUDIT_COLUMNS = ("time", "n_common", "n_original", "removed", "mode")
TSK_INDEX = list(mwr_cache.VARIABLES).index("TSK")
MAP_SHAPE = mwr_cache._MAP_X.shape


def _read_landmask_only(path: Path) -> np.ndarray:
    with Dataset(path) as nc:
        if "LANDMASK" not in nc.variables:
            raise KeyError(f"Missing LANDMASK: {path}")
        arr = np.ma.asarray(nc.variables["LANDMASK"][0], dtype=float)
    return np.asarray(np.ma.filled(arr, np.nan), dtype=float)


def _nr_tsk_land_interpolator(nr_lats: np.ndarray, nr_lons: np.ndarray,
                              nr_tsk: np.ndarray, nr_landmask: np.ndarray,
                              center_lat: float, center_lon: float,
                              path: Path) -> LinearNDInterpolator:
    """Same vertices as plot_rmse._nr_interpolator, stacked [TSK, land_flag]."""
    sel = plot_rmse.latlon_distance_km(
        nr_lats, nr_lons, center_lat, center_lon) <= plot_rmse.NR_BUFFER_KM
    pts = np.column_stack((nr_lons[sel], nr_lats[sel]))
    vals = np.asarray(nr_tsk, dtype=float)[sel]
    ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
    if int(ok.sum()) < 3:
        raise ValueError(
            f"Not enough NR TSK points within {plot_rmse.NR_BUFFER_KM:g} km: {path}")
    land = np.asarray(nr_landmask, dtype=float)[sel]
    land_flag = np.where(np.isfinite(land) & (land == 0.0), 0.0, 1.0)
    stacked = np.column_stack((vals[ok], land_flag[ok]))
    return LinearNDInterpolator(pts[ok], stacked, fill_value=np.nan)


def nr_ocean_mask(nr_on_tsk: np.ndarray, land_on: np.ndarray) -> np.ndarray:
    """True only where NR TSK is finite and every contributing vertex is ocean."""
    nr_on = np.asarray(nr_on_tsk, dtype=float)
    land = np.asarray(land_on, dtype=float)
    return np.isfinite(nr_on) & np.isfinite(land) & (land <= LAND_EPS)


def _array_equal(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a, b) or (
            np.array_equal(np.isnan(a), np.isnan(b))
            and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])))


def _rows_equal(a: np.ndarray, b: np.ndarray, axis: int = 0) -> bool:
    return _array_equal(a, b)


def _load_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for key in mwr_cache.CACHE_KEYS:
            if key not in z.files:
                raise ValueError(f"{path}: missing cache key {key}")
            arrays[key] = np.asarray(z[key])
    return arrays


def _validate_summary(tname: str, summary: dict, members: list[str]) -> None:
    if summary.get("time") != tname:
        raise ValueError(f"CSV summary time mismatch: {summary.get('time')!r} != {tname!r}")
    for var in mwr_cache.VARIABLES:
        excluded = list(summary["excluded_members"][var])
        if excluded != sorted(set(excluded)):
            raise ValueError(f"Invalid excluded member metadata for {var} at {tname}: {excluded}")
        if set(excluded) - set(members):
            raise ValueError(f"Unknown excluded members for {var} at {tname}: "
                             f"{sorted(set(excluded) - set(members))}")
        expected_n = len(members) - len(excluded)
        if int(summary["n_members"][var]) != expected_n:
            raise ValueError(f"n_members metadata mismatch for {var} at {tname}: "
                             f"{summary['n_members'][var]} != {expected_n}")
    center = [float(x) for x in summary["center"]]
    if len(center) != 3 or not all(np.isfinite(center)):
        raise ValueError(f"Non-finite CSV center at {tname}")


def _read_tsk_mean_points_from_sig(csv_sig: list[list], tname: str) -> list[float]:
    for entry in csv_sig:
        path = Path(entry[0])
        if path.name == TSK_CSV:
            df = pd.read_csv(path, dtype={
                "time": str, "experiment": str, "filter": str,
            }, keep_default_na=False)
            if "mean_points" not in df.columns:
                raise ValueError(f"{path}: missing CSV columns ['mean_points']")
            vals = []
            for exp, filt in mwr_cache.GROUPS:
                sub = df[(df["time"].astype(str) == tname)
                         & (df["experiment"].astype(str) == exp)
                         & (df["filter"].astype(str) == filt)]
                if len(sub) != 1:
                    raise ValueError(
                        f"Old TSK CSV expected one row for {tname} {exp}/{filt}, "
                        f"got {len(sub)}")
                val = pd.to_numeric(sub["mean_points"], errors="coerce").iloc[0]
                if not np.isfinite(val):
                    raise ValueError(f"{path}: non-finite mean_points at {tname} {exp}/{filt}")
                vals.append(float(val))
            return vals
    raise ValueError(f"Missing old TSK CSV signature for {tname}")


def _check_mean_points(tname: str, summary: dict, n_original: int) -> None:
    mean_points = summary.get("csv_mean_points")
    if mean_points is None or len(mean_points) != len(mwr_cache.GROUPS):
        raise ValueError(f"Missing CSV mean_points metadata at {tname}")
    for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
        mp = float(mean_points[gi])
        if not np.isfinite(mp) or abs(mp - float(n_original)) > MEAN_POINTS_TOL:
            raise ValueError(
                f"mean_points mismatch for TSK {tname} {exp}/{filt}: "
                f"CSV {mp!r} != original footprint {n_original}")


def _ocean_cache_if_valid(path: Path, tname: str, summary: dict, members: list[str],
                          inputs_sig: list[list], csv_sig: list[list],
                          old_cache_sig: list[list],
                          old_arrays: dict[str, np.ndarray]) -> dict | None:
    if not path.is_file():
        return None
    try:
        arrays = _load_npz_arrays(path)
        if any(k not in arrays for k in mwr_cache.CACHE_KEYS):
            return None
        if mwr_cache._scalar_str(arrays["time"]) != tname:
            return None
        meta = json.loads(mwr_cache._scalar_str(arrays["metadata"]))
    except Exception:
        return None
    metrics = np.asarray(arrays["metrics"], dtype=float)
    radial = np.asarray(arrays["radial"], dtype=float)
    maps = np.asarray(arrays["maps"], dtype=float)
    member_rmse = np.asarray(arrays["member_rmse"], dtype=float)
    if metrics.shape != (2, len(mwr_cache.GROUPS), 3):
        return None
    if radial.shape != (2, len(mwr_cache.GROUPS), mwr_cache.N_RINGS):
        return None
    if maps.shape != (2, len(mwr_cache.GROUPS)) + MAP_SHAPE:
        return None
    if member_rmse.shape != (2, len(mwr_cache.GROUPS)):
        return None
    if meta.get("cache_version") != OCEAN_CACHE_VERSION:
        return None
    if meta.get("time") != tname:
        return None
    if meta.get("variables") != list(mwr_cache.VARIABLES):
        return None
    if meta.get("groups") != [list(g) for g in mwr_cache.GROUPS]:
        return None
    if meta.get("members") != list(members):
        return None
    expected_excluded = {var: list(summary["excluded_members"][var])
                         for var in mwr_cache.VARIABLES}
    if meta.get("excluded_members") != expected_excluded:
        return None
    expected_counts = {var: int(summary["n_members"][var])
                       for var in mwr_cache.VARIABLES}
    if meta.get("n_members") != expected_counts:
        return None
    if meta.get("source_cycle") != summary["source_cycle"]:
        return None
    cached_center = meta.get("center")
    if not isinstance(cached_center, list) or len(cached_center) != 3:
        return None
    if not mwr_cache._centers_match([float(x) for x in cached_center],
                                    [float(x) for x in summary["center"]]):
        return None
    if meta.get("inputs") != inputs_sig or meta.get("csv_inputs") != csv_sig:
        return None
    if meta.get("old_cache") != old_cache_sig:
        return None
    if meta.get("land_epsilon") != LAND_EPS:
        return None
    support = meta.get("support")
    if not isinstance(support, dict):
        return None
    try:
        n_original = int(support["n_original"])
        n_common = int(support["n_common"])
        removed = int(support["removed"])
        mode = support["mode"]
    except (KeyError, TypeError, ValueError):
        return None
    if (isinstance(support.get("n_original"), bool)
            or isinstance(support.get("n_common"), bool)
            or isinstance(support.get("removed"), bool)):
        return None
    if mode not in ("reuse", "recompute"):
        return None
    if n_original <= 0 or n_common <= 0 or removed < 0:
        return None
    if removed != n_original - n_common:
        return None
    if mode != ("reuse" if removed == 0 else "recompute"):
        return None
    if "csv_mean_points" in summary:
        try:
            _check_mean_points(tname, summary, n_original)
        except ValueError:
            return None
    # T2 arrays must be exact copies of the old v2 cache.
    for key in ("metrics", "radial", "maps", "member_rmse"):
        old_row = np.asarray(old_arrays[key])[0]
        new_row = ({"metrics": metrics, "radial": radial, "maps": maps,
                    "member_rmse": member_rmse}[key])[0]
        if not _rows_equal(new_row, old_row):
            return None
    if mode == "reuse":
        for key in ("metrics", "radial", "maps", "member_rmse"):
            old_row = np.asarray(old_arrays[key])[TSK_INDEX]
            new_row = ({"metrics": metrics, "radial": radial, "maps": maps,
                        "member_rmse": member_rmse}[key])[TSK_INDEX]
            if not _rows_equal(new_row, old_row):
                return None
    arrays["metrics"] = metrics
    arrays["radial"] = radial
    arrays["maps"] = maps
    arrays["member_rmse"] = member_rmse
    return {"arrays": arrays, "meta": meta}


def _recompute_tsk(root: Path, t: datetime, summary: dict, members: list[str],
                   active_tsk_members: list[str], geom_lats: np.ndarray,
                   original_mask: np.ndarray, common_mask: np.ndarray,
                   nr_on_tsk: np.ndarray, ring_idx: np.ndarray,
                   x_native: np.ndarray, y_native: np.ndarray) -> dict[str, np.ndarray]:
    root = Path(root)
    tname = plot_rmse.wrf_time_name(t)
    groups = list(mwr_cache.GROUPS)
    n_orig = int(original_mask.sum())
    n_common = int(common_mask.sum())
    member_rmse_row = np.full(len(groups), np.nan, dtype=float)
    radial_row = np.full((len(groups), mwr_cache.N_RINGS), np.nan, dtype=float)
    metrics_row = np.full((len(groups), 3), np.nan, dtype=float)
    maps_row = np.full((len(groups),) + MAP_SHAPE, np.nan, dtype=float)
    x_orig = x_native[original_mask]
    y_orig = y_native[original_mask]
    common_in_orig = common_mask[original_mask]
    obs_common = nr_on_tsk[common_mask]

    for gi, (exp, filt) in enumerate(groups):
        old_rmses = []
        new_rmses = []
        member_fields = []
        radial_sum = np.zeros(mwr_cache.N_RINGS, dtype=float)
        radial_count = np.zeros(mwr_cache.N_RINGS, dtype=int)
        for member in active_tsk_members:
            mf = plot_rmse.member_file(root, exp, filt, member, t)
            lats, lons, fields = plot_rmse.read_fields(mf, ["TSK"])
            if "TSK" not in fields:
                raise KeyError(f"Member file missing variable TSK: {mf}")
            vals = np.asarray(fields["TSK"], dtype=float)
            if vals.shape != geom_lats.shape:
                raise ValueError(
                    f"Member TSK shape {vals.shape} != member grid shape "
                    f"{geom_lats.shape}: {mf}")
            bad = original_mask & ~np.isfinite(vals)
            if np.any(bad):
                raise ValueError(
                    f"Unexpected non-finite TSK data at {int(bad.sum())} valid "
                    f"grid points within {plot_rmse.INNER_RADIUS_KM:g} km: {mf}")
            old_rmses.append(plot_rmse.spatial_rmse(vals, nr_on_tsk, original_mask))
            new_rmses.append(plot_rmse.spatial_rmse(vals, nr_on_tsk, common_mask))
            member_fields.append(np.asarray(vals[common_mask], dtype=float))
            for k in range(mwr_cache.N_RINGS):
                rmask = common_mask & (ring_idx == k)
                if np.any(rmask):
                    rval = plot_rmse.spatial_rmse(vals, nr_on_tsk, rmask)
                    if np.isfinite(rval):
                        radial_sum[k] += rval
                        radial_count[k] += 1

        old_arr = np.asarray(old_rmses, dtype=float)
        finite = np.isfinite(old_arr)
        count = int(finite.sum())
        expected_count = int(summary["n_members"]["TSK"])
        if len(old_arr) != expected_count or count != expected_count:
            raise ValueError(
                f"Member count mismatch for TSK {tname} {exp}/{filt}: "
                f"computed {count} of {len(old_arr)}, CSV metadata {expected_count}")
        old_mean = float(np.mean(old_arr[finite])) if count else np.nan
        ref = float(summary["csv_rmse"]["TSK"][gi])
        diff = abs(old_mean - ref)
        if not (np.isfinite(old_mean) and np.isfinite(ref)) or diff > mwr_cache.RMSE_TOL_K:
            raise ValueError(
                f"RMSE mismatch for TSK {tname} {exp}/{filt}: "
                f"computed {old_mean!r}, CSV {ref!r}, |diff|={diff!r} > "
                f"{mwr_cache.RMSE_TOL_K}")

        new_arr = np.asarray(new_rmses, dtype=float)
        finite_new = np.isfinite(new_arr)
        if int(finite_new.sum()) != expected_count:
            raise ValueError(
                f"New common-mask member count mismatch for TSK {tname} {exp}/{filt}: "
                f"computed {int(finite_new.sum())} of {len(new_arr)}, expected "
                f"{expected_count}")
        member_rmse_row[gi] = float(np.mean(new_arr[finite_new]))
        radial_row[gi] = np.where(
            radial_count > 0,
            radial_sum / np.maximum(radial_count, 1), np.nan)

        stack = np.stack(member_fields, axis=0)
        common = np.all(np.isfinite(stack), axis=0)
        if np.any(common):
            obs = obs_common[common]
            metrics_row[gi] = mwr_cache.ensemble_metrics(stack[:, common], obs)
        if n_common > 0 and n_orig >= 3:
            avg_sq = np.mean((stack - obs_common) ** 2, axis=0)
            sq_full = np.full(n_orig, np.nan, dtype=float)
            sq_full[common_in_orig] = avg_sq
            maps_row[gi] = mwr_cache._interp_squared_error(x_orig, y_orig, sq_full)

    return {
        "member_rmse": member_rmse_row,
        "radial": radial_row,
        "metrics": metrics_row,
        "maps": maps_row,
    }


def _result(tname: str, status: str, support: dict,
            tsk_member_rmse: np.ndarray) -> dict:
    return {
        "time": tname,
        "status": status,
        "support": {
            "n_common": int(support["n_common"]),
            "n_original": int(support["n_original"]),
            "removed": int(support["removed"]),
            "mode": str(support["mode"]),
        },
        "tsk_member_rmse": np.asarray(tsk_member_rmse, dtype=float).copy(),
    }


def process_time(root: Path, t: datetime, summary: dict, out_cache_dir: Path,
                 old_cache_dir: Path, csv_sig: list[list],
                 members: list[str]) -> dict:
    root = Path(root)
    out_cache_dir = Path(out_cache_dir)
    old_cache_dir = Path(old_cache_dir)
    members = list(members)
    tname = plot_rmse.wrf_time_name(t)
    _validate_summary(tname, summary, members)
    if "csv_mean_points" not in summary:
        summary = dict(summary)
        summary["csv_mean_points"] = _read_tsk_mean_points_from_sig(csv_sig, tname)
    clat, clon, cpres = (float(x) for x in summary["center"])
    excluded_by_var = {
        var: list(summary["excluded_members"][var]) for var in mwr_cache.VARIABLES
    }
    input_paths = mwr_cache.input_paths_for_time(root, t, members, excluded_by_var)
    inputs_sig = mwr_cache._file_signature(input_paths)

    old_path = old_cache_dir / f"{t.strftime('%H%M')}.npz"
    if not mwr_cache._cache_is_valid(
            old_path, tname, summary, members, inputs_sig, csv_sig):
        raise ValueError(
            f"Old mwr_cache_v2 NPZ missing, stale, or invalid for {tname}: {old_path}")
    old_cache_sig = mwr_cache._file_signature([old_path])
    old_arrays = _load_npz_arrays(old_path)

    new_path = out_cache_dir / f"{t.strftime('%H%M')}.npz"
    cached = _ocean_cache_if_valid(
        new_path, tname, summary, members, inputs_sig, csv_sig,
        old_cache_sig, old_arrays)
    if cached is not None:
        support = cached["meta"]["support"]
        return _result(
            tname, "hit", support, cached["arrays"]["member_rmse"][TSK_INDEX])

    excluded_tsk = set(excluded_by_var["TSK"])
    active_tsk_members = [m for m in members if m not in excluded_tsk]
    if not active_tsk_members:
        raise ValueError(f"No active TSK members at {tname}")

    nrf = plot_rmse.nr_file(root, t)
    nr_lats, nr_lons, nr_fields = plot_rmse.read_fields(nrf, ["TSK", "LANDMASK"])
    for var in ("TSK", "LANDMASK"):
        if var not in nr_fields:
            raise KeyError(f"NR file missing variable {var}: {nrf}")
        if nr_fields[var].shape != nr_lats.shape:
            raise ValueError(
                f"NR {var} shape {nr_fields[var].shape} != XLAT shape "
                f"{nr_lats.shape}: {nrf}")
    interp = _nr_tsk_land_interpolator(
        nr_lats, nr_lons, nr_fields["TSK"], nr_fields["LANDMASK"],
        clat, clon, nrf)

    mask_paths = [
        plot_rmse.member_file(root, exp, filt, member, t)
        for exp, filt in mwr_cache.GROUPS
        for member in active_tsk_members
    ]
    geom_lats = geom_lons = None
    radius_mask = ring_idx = x_native = y_native = None
    nr_on_tsk = None
    original_mask = common_mask = None
    n_original = 0
    for pi, mf in enumerate(mask_paths):
        if pi == 0:
            lats, lons, fields = plot_rmse.read_fields(mf, ["LANDMASK"])
            if "LANDMASK" not in fields:
                raise KeyError(f"Missing LANDMASK: {mf}")
            lm = np.asarray(fields["LANDMASK"], dtype=float)
            if lm.shape != lats.shape:
                raise ValueError(f"LANDMASK shape {lm.shape} != XLAT shape "
                                 f"{lats.shape}: {mf}")
            if not (np.isfinite(lats).all() and np.isfinite(lons).all()):
                raise ValueError(f"Non-finite geometry in {mf}")
            geom_lats, geom_lons = lats, lons
            dist_km = plot_rmse.latlon_distance_km(
                geom_lats, geom_lons, clat, clon)
            radius_mask = dist_km <= plot_rmse.INNER_RADIUS_KM
            ring_idx = mwr_cache.ring_indices(dist_km)
            x_native, y_native = mwr_cache.relative_km(
                geom_lats, geom_lons, clat, clon)
            res = np.asarray(interp(geom_lons, geom_lats), dtype=float)
            if res.shape != geom_lats.shape + (2,):
                raise ValueError(
                    f"Unexpected NR interpolation shape {res.shape} for {nrf}")
            nr_on_tsk = res[..., 0]
            land_on = res[..., 1]
            nr_ocean = nr_ocean_mask(nr_on_tsk, land_on)
            original_mask = radius_mask & np.isfinite(nr_on_tsk)
            n_original = int(original_mask.sum())
            if n_original == 0:
                raise ValueError(
                    f"No valid TSK grid points within "
                    f"{plot_rmse.INNER_RADIUS_KM:g} km: {nrf}")
            _check_mean_points(tname, summary, n_original)
            common_mask = original_mask & nr_ocean
        else:
            lm = _read_landmask_only(mf)
            if lm.shape != geom_lats.shape:
                raise ValueError(
                    f"LANDMASK shape {lm.shape} != member grid shape "
                    f"{geom_lats.shape}: {mf}")
        common_mask &= np.isfinite(lm) & (lm == 0.0)

    n_common = int(common_mask.sum())
    if n_common == 0:
        raise ValueError(f"No common ocean TSK grid points at {tname}")
    removed = n_original - n_common
    support_identical = bool(np.array_equal(common_mask, original_mask))
    mode = "reuse" if support_identical else "recompute"
    support = {
        "n_original": int(n_original),
        "n_common": int(n_common),
        "removed": int(removed),
        "mode": mode,
    }

    metrics = np.array(old_arrays["metrics"], dtype=float, copy=True)
    radial = np.array(old_arrays["radial"], dtype=float, copy=True)
    maps = np.array(old_arrays["maps"], dtype=float, copy=True)
    member_rmse = np.array(old_arrays["member_rmse"], dtype=float, copy=True)
    if mode == "recompute":
        rows = _recompute_tsk(
            root, t, summary, members, active_tsk_members,
            geom_lats, original_mask, common_mask, nr_on_tsk, ring_idx,
            x_native, y_native)
        metrics[TSK_INDEX] = rows["metrics"]
        radial[TSK_INDEX] = rows["radial"]
        maps[TSK_INDEX] = rows["maps"]
        member_rmse[TSK_INDEX] = rows["member_rmse"]

    metadata = {
        "cache_version": OCEAN_CACHE_VERSION,
        "time": tname,
        "center": [clat, clon, cpres],
        "source_cycle": summary["source_cycle"],
        "variables": list(mwr_cache.VARIABLES),
        "groups": [list(g) for g in mwr_cache.GROUPS],
        "members": list(members),
        "excluded_members": {
            var: list(summary["excluded_members"][var])
            for var in mwr_cache.VARIABLES
        },
        "n_members": {
            var: int(summary["n_members"][var]) for var in mwr_cache.VARIABLES
        },
        "inputs": inputs_sig,
        "csv_inputs": csv_sig,
        "old_cache": old_cache_sig,
        "land_epsilon": LAND_EPS,
        "support": support,
    }
    arrays = {
        "time": np.array(tname),
        "metrics": metrics,
        "radial": radial,
        "maps": maps,
        "member_rmse": member_rmse,
        "metadata": np.array(json.dumps(
            metadata, sort_keys=True, separators=(",", ":"))),
    }
    mwr_cache.save_cache_atomic(new_path, arrays)
    return _result(tname, "computed", support, member_rmse[TSK_INDEX])


def process_job(job: tuple) -> dict:
    return process_time(*job)


def load_old_tsk_table(csv_dir: Path) -> pd.DataFrame:
    path = Path(csv_dir) / TSK_CSV
    if not path.is_file():
        raise FileNotFoundError(f"Missing old TSK CSV: {path}")
    df = pd.read_csv(path, dtype={
        "time": str, "experiment": str, "filter": str,
        "excluded_members": str, "source_cycle": str,
    }, keep_default_na=False)
    required = ["time", "experiment", "filter", "rmse_k", "mean_points"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing CSV columns {missing}")
    df = df.copy()
    for col in ("time", "experiment", "filter"):
        df[col] = df[col].astype(str)
    for col in ("rmse_k", "mean_points"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{path}: non-finite {col} values")
    return df


def _attach_mean_points(summaries: dict, times: tuple[datetime, ...],
                        old_tsk_df: pd.DataFrame) -> None:
    for t in times:
        tname = plot_rmse.wrf_time_name(t)
        vals = []
        for exp, filt in mwr_cache.GROUPS:
            sub = old_tsk_df[(old_tsk_df["time"] == tname)
                             & (old_tsk_df["experiment"] == exp)
                             & (old_tsk_df["filter"] == filt)]
            if len(sub) != 1:
                raise ValueError(
                    f"Old TSK CSV expected one row for {tname} {exp}/{filt}, "
                    f"got {len(sub)}")
            vals.append(float(sub["mean_points"].iloc[0]))
        summaries[t]["csv_mean_points"] = vals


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


def _copy_file_atomic(src: Path, dst: Path) -> None:
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"Missing input file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent), prefix=f".{dst.stem}.", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp_name)
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_audit(out_dir: Path, results: list[dict]) -> Path:
    rows = [{
        "time": res["time"],
        "n_common": int(res["support"]["n_common"]),
        "n_original": int(res["support"]["n_original"]),
        "removed": int(res["support"]["removed"]),
        "mode": str(res["support"]["mode"]),
    } for res in results]
    df = pd.DataFrame.from_records(rows, columns=list(AUDIT_COLUMNS))
    path = Path(out_dir) / "mask_audit.csv"
    _write_dataframe_atomic(df, path)
    return path


def build_new_tsk_table(old_tsk_df: pd.DataFrame, results: list[dict]) -> pd.DataFrame:
    df = old_tsk_df.copy()
    for col in ("baseline_rmse_k", "improvement_percent"):
        if col not in df.columns:
            df[col] = np.nan
    for res in results:
        tname = res["time"]
        support = res["support"]
        rmses = np.asarray(res["tsk_member_rmse"], dtype=float)
        if rmses.shape != (len(mwr_cache.GROUPS),):
            raise ValueError(f"Unexpected TSK RMSE vector shape for {tname}: {rmses.shape}")
        for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
            sub = df[(df["time"] == tname) & (df["experiment"] == exp)
                     & (df["filter"] == filt)]
            if len(sub) != 1:
                raise ValueError(
                    f"Old TSK CSV expected one row for {tname} {exp}/{filt}, "
                    f"got {len(sub)}")
            idx = sub.index[0]
            df.loc[idx, "mean_points"] = float(support["n_common"])
            df.loc[idx, "rmse_k"] = float(rmses[gi])
        base_sub = df[(df["time"] == tname)
                      & (df["experiment"] == plot_rmse.BASELINE[0])
                      & (df["filter"] == plot_rmse.BASELINE[1])]
        if len(base_sub) != 1:
            raise ValueError(f"Missing baseline row for {tname}")
        base_val = float(base_sub["rmse_k"].iloc[0])
        time_mask = df["time"] == tname
        vals = pd.to_numeric(df.loc[time_mask, "rmse_k"], errors="coerce").astype(float)
        df.loc[time_mask, "baseline_rmse_k"] = base_val
        if np.isfinite(base_val) and base_val != 0.0:
            df.loc[time_mask, "improvement_percent"] = (
                (base_val - vals) / base_val * 100.0).to_numpy()
        else:
            df.loc[time_mask, "improvement_percent"] = np.nan
    return df


def _write_tsk_plots(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    plot_df = df.assign(time_dt=pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S"))
    abs_label = plot_rmse.axis_labels("TSK")[0].replace("TSK", OCEAN_LABEL, 1)
    rel_label = plot_rmse.axis_labels("TSK")[1].replace("TSK", OCEAN_LABEL, 1)
    paths = []
    for ext in ("png", "pdf"):
        abs_path = out_dir / f"tsk_rmse_absolute.{ext}"
        rel_path = out_dir / f"tsk_rmse_relative.{ext}"
        plot_rmse.plot_series(plot_df, "rmse_k", abs_label, abs_path)
        plot_rmse.plot_series(
            plot_df, "improvement_percent", rel_label, rel_path, percent=True)
        paths.extend([abs_path, rel_path])
    return paths


def _relabel_variable(df: pd.DataFrame) -> pd.DataFrame:
    if "variable" not in df.columns:
        return df
    out = df.copy()
    out.loc[out["variable"] == "TSK", "variable"] = OCEAN_LABEL
    return out


def write_mwr_figures(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    csv_lookup, cache = plot_mwr.load_inputs(out_dir, out_dir / "cache")
    fig1_df = plot_mwr.compute_fig1_table(csv_lookup)
    fig2_values, fig2_df = plot_mwr.compute_fig2(cache)
    fig3_df = plot_mwr.compute_fig3_table(cache)
    fig4_reduction, fig4_counts = plot_mwr.compute_fig4(cache)
    fig1_df = _relabel_variable(fig1_df)
    fig2_df = _relabel_variable(fig2_df)
    fig3_df = _relabel_variable(fig3_df)
    old_vars = plot_mwr.VARIABLES
    ocean_vars = tuple(OCEAN_LABEL if v == "TSK" else v for v in old_vars)
    paths: list[Path] = []
    plot_mwr.VARIABLES = ocean_vars
    try:
        fig1_csv = out_dir / "fig1_contributions.csv"
        fig1_df.to_csv(fig1_csv, index=False)
        paths.append(fig1_csv)
        paths.extend(plot_mwr.plot_fig1(fig1_df, out_dir))
        fig2_csv = out_dir / "fig2_radius_time.csv"
        fig2_df.to_csv(fig2_csv, index=False)
        paths.append(fig2_csv)
        paths.extend(plot_mwr.plot_fig2(fig2_values, out_dir))
        fig3_csv = out_dir / "fig3_ensemble.csv"
        fig3_df.to_csv(fig3_csv, index=False)
        paths.append(fig3_csv)
        paths.extend(plot_mwr.plot_fig3(fig3_df, out_dir))
        paths.extend(plot_mwr.write_fig4_tables(fig4_reduction, fig4_counts, out_dir))
        paths.extend(plot_mwr.plot_fig4(fig4_reduction, out_dir))
    finally:
        plot_mwr.VARIABLES = old_vars
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--old-cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    root = Path(args.root)
    csv_dir = Path(args.csv_dir)
    old_cache_dir = Path(args.old_cache_dir)
    out_dir = Path(args.out_dir)
    out_res = out_dir.resolve()
    for label, path in (("root", root), ("csv-dir", csv_dir),
                        ("old-cache-dir", old_cache_dir)):
        if out_res == path.resolve():
            parser.error(f"--out-dir must be separate from --{label}")
    if (out_dir / "cache").resolve() == old_cache_dir.resolve():
        parser.error("--out-dir/cache must be separate from --old-cache-dir")

    times = mwr_cache.expected_times()
    members = list(plot_rmse.MEMBERS)
    old_tsk_df = load_old_tsk_table(csv_dir)
    summaries, csv_sig = mwr_cache.load_csv_summary(
        csv_dir, times=times, members=members)
    _attach_mean_points(summaries, times, old_tsk_df)

    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (root, t, summaries[t], cache_dir, old_cache_dir, csv_sig, tuple(members))
        for t in times
    ]
    results: list[dict] = []
    if args.workers == 1:
        for i, (t, job) in enumerate(zip(times, jobs), start=1):
            tname = plot_rmse.wrf_time_name(t)
            print(f"Processing {tname} ({i}/{len(times)})", flush=True)
            res = process_job(job)
            print(f"Done {tname} ({i}/{len(times)}): {res['status']}", flush=True)
            results.append(res)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, (t, res) in enumerate(
                    zip(times, executor.map(process_job, jobs)), start=1):
                tname = plot_rmse.wrf_time_name(t)
                print(f"Done {tname} ({i}/{len(times)}): {res['status']}", flush=True)
                results.append(res)

    audit_path = _write_audit(out_dir, results)
    new_tsk_df = build_new_tsk_table(old_tsk_df, results)
    tsk_csv_path = out_dir / TSK_CSV
    _write_dataframe_atomic(new_tsk_df, tsk_csv_path)
    t2_csv_path = out_dir / T2_CSV
    _copy_file_atomic(csv_dir / T2_CSV, t2_csv_path)
    saved = [audit_path, tsk_csv_path, t2_csv_path]
    saved.extend(_write_tsk_plots(new_tsk_df, out_dir))
    saved.extend(write_mwr_figures(out_dir))
    for path in saved:
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
