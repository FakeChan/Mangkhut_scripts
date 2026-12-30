#!/usr/bin/env python3
"""Build compact per-time MWR Mangkhut caches (T2/TSK) for plotting."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import plot_rmse

CACHE_VERSION = "mwr_cache_v2"
VARIABLES = ("T2", "TSK")
GROUPS = tuple((exp, filt) for exp in plot_rmse.EXPERIMENTS for filt in plot_rmse.FILTERS)
EXCLUSIONS = {
    "T2": plot_rmse.parse_exclude_member_at([
        "2018-09-10_08:30:00=033",
        "2018-09-10_08:30:00=048",
    ]),
    "TSK": plot_rmse.parse_exclude_member_at([
        "2018-09-10_08:30:00=033",
    ]),
}
START_TIME = "2018-09-10_00:30:00"
END_TIME = "2018-09-10_09:00:00"
STEP_MINUTES = 30
EARTH_RADIUS_KM = 6371.0
N_RINGS = 15
RING_WIDTH_KM = 10.0
MAP_AXIS_KM = np.linspace(-150.0, 150.0, 101)
_MAP_Y, _MAP_X = np.meshgrid(MAP_AXIS_KM, MAP_AXIS_KM, indexing="ij")
_MAP_IN_DISK = (_MAP_X**2 + _MAP_Y**2) <= plot_rmse.INNER_RADIUS_KM**2
RMSE_TOL_K = 1e-6
REQUIRED_CSV_COLS = (
    "time", "experiment", "filter", "center_lat", "center_lon",
    "center_pressure", "n_members", "excluded_members", "source_cycle",
)
CACHE_KEYS = ("time", "metrics", "radial", "maps", "member_rmse", "metadata")


def expected_times() -> tuple[datetime, ...]:
    return tuple(plot_rmse.build_times(START_TIME, END_TIME, STEP_MINUTES))


def relative_km(lats: np.ndarray, lons: np.ndarray,
                center_lat: float, center_lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Storm-relative (x east, y north) km coordinates."""
    lat = np.asarray(lats, dtype=float)
    lon = np.asarray(lons, dtype=float)
    deg = np.pi / 180.0
    dlat = lat - center_lat
    dlon = (lon - center_lon + 180.0) % 360.0 - 180.0
    y = dlat * deg * EARTH_RADIUS_KM
    x = dlon * deg * EARTH_RADIUS_KM * np.cos(center_lat * deg)
    return x, y


def ring_indices(distance_km: np.ndarray) -> np.ndarray:
    idx = np.floor(np.asarray(distance_km, dtype=float) / RING_WIDTH_KM).astype(int)
    return np.clip(idx, 0, N_RINGS - 1)


def empirical_crps_pointwise(ensemble: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Exact empirical CRPS for sorted ensemble, pointwise.

    ensemble shape (n_members, ...); obs broadcastable to ensemble[0].
    CRPS = mean_i |x_i - y| - (1/(2 n^2)) sum_ij |x_i - x_j|
         = mean_i |x_i - y| - (1/n^2) sum_i (2 i - n - 1) x_(i).
    """
    ens = np.sort(np.asarray(ensemble, dtype=float), axis=0)
    obs = np.asarray(obs, dtype=float)
    n = ens.shape[0]
    if n < 1:
        raise ValueError("empirical_crps_pointwise requires at least one member")
    mean_abs = np.mean(np.abs(ens - obs), axis=0)
    weights = 2.0 * np.arange(1, n + 1, dtype=float) - n - 1.0
    weights = weights.reshape((n,) + (1,) * (ens.ndim - 1))
    spread_term = np.sum(weights * ens, axis=0) / (n * n)
    return mean_abs - spread_term


def ensemble_metrics(ensemble: np.ndarray, nr: np.ndarray) -> np.ndarray:
    """Return [ensemble-mean field RMSE, RMS sample spread, mean CRPS] in K."""
    ens = np.asarray(ensemble, dtype=float)
    obs = np.asarray(nr, dtype=float)
    if ens.ndim != 2 or ens.shape[0] < 1 or ens.shape[1] < 1:
        return np.full(3, np.nan, dtype=float)
    mean_field = np.mean(ens, axis=0)
    rmse = float(np.sqrt(np.mean((mean_field - obs) ** 2)))
    spread = (float(np.sqrt(np.mean(np.var(ens, axis=0, ddof=1))))
              if ens.shape[0] > 1 else np.nan)
    crps = float(np.mean(empirical_crps_pointwise(ens, obs)))
    return np.array([rmse, spread, crps], dtype=float)


def _parse_float(text: str, field: str, path: Path, rownum: int) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: row {rownum}: invalid {field}={text!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"{path}: row {rownum}: non-finite {field}={text!r}")
    return value


def _parse_int(text: str, field: str, path: Path, rownum: int) -> int:
    value = _parse_float(text, field, path, rownum)
    if not float(value).is_integer():
        raise ValueError(f"{path}: row {rownum}: non-integer {field}={text!r}")
    return int(value)


def _file_signature(paths: list[Path]) -> list[list]:
    sig: list[list] = []
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing input file: {p}")
        st = p.stat()
        sig.append([str(p.resolve()), int(st.st_size), int(st.st_mtime_ns)])
    return sig


def _centers_match(a: list[float], b: list[float]) -> bool:
    return (abs(a[0] - b[0]) <= 1e-9 and abs(a[1] - b[1]) <= 1e-9
            and abs(a[2] - b[2]) <= 1e-6)


def load_csv_summary(csv_dir: Path, times: tuple[datetime, ...] | None = None,
                     members: list[str] | None = None,
                     exclusions: dict | None = None) -> tuple[dict, list[list]]:
    """Validate old CSVs and return per-time metadata plus CSV file signature."""
    csv_dir = Path(csv_dir)
    times = expected_times() if times is None else tuple(times)
    members = list(plot_rmse.MEMBERS) if members is None else list(members)
    exclusions = EXCLUSIONS if exclusions is None else exclusions
    time_names = {plot_rmse.wrf_time_name(t): t for t in times}
    group_names = list(GROUPS)

    csv_paths = [csv_dir / f"{var.lower()}_rmse_timeseries.csv" for var in VARIABLES]
    signatures = _file_signature(csv_paths)
    parsed: dict[tuple[str, str, tuple[str, str]], dict] = {}
    for var, path in zip(VARIABLES, csv_paths):
        rmse_col = plot_rmse.VARIABLE_SPECS[var]["rmse_col"]
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            missing = [c for c in (*REQUIRED_CSV_COLS, rmse_col) if c not in fields]
            if missing:
                raise ValueError(f"{path}: missing CSV columns {missing}")
            rows = list(reader)
        expected_rows = len(times) * len(GROUPS)
        if len(rows) != expected_rows:
            raise ValueError(f"{path}: expected {expected_rows} rows, got {len(rows)}")
        for rownum, row in enumerate(rows, start=2):
            tname = (row.get("time") or "").strip()
            if tname not in time_names:
                raise ValueError(f"{path}: row {rownum}: unexpected time {tname!r}")
            key = ((row.get("experiment") or "").strip(),
                   (row.get("filter") or "").strip())
            if key not in GROUPS:
                raise ValueError(f"{path}: row {rownum}: unexpected group {key!r}")
            table_key = (var, tname, key)
            if table_key in parsed:
                raise ValueError(f"{path}: row {rownum}: duplicate row for {tname} {key}")
            parsed[table_key] = {
                "center_lat": _parse_float(row.get("center_lat"), "center_lat", path, rownum),
                "center_lon": _parse_float(row.get("center_lon"), "center_lon", path, rownum),
                "center_pressure": _parse_float(
                    row.get("center_pressure"), "center_pressure", path, rownum),
                "n_members": _parse_int(row.get("n_members"), "n_members", path, rownum),
                "excluded_members": (row.get("excluded_members") or "").strip(),
                "source_cycle": (row.get("source_cycle") or "").strip(),
                "rmse": _parse_float(row.get(rmse_col), rmse_col, path, rownum),
            }

    summaries: dict[datetime, dict] = {}
    for t in times:
        tname = plot_rmse.wrf_time_name(t)
        expected_cycle = plot_rmse.cycle_dir_for_time(t)
        center = None
        var_excluded: dict[str, list[str]] = {}
        var_n_members: dict[str, int] = {}
        for var in VARIABLES:
            excluded = tuple(sorted(exclusions.get(var, {}).get(t, ())))
            excluded_set = set(excluded)
            if excluded_set - set(members):
                raise ValueError(f"Unknown excluded members for {var} at {tname}: "
                                 f"{sorted(excluded_set - set(members))}")
            if excluded_set >= set(members):
                raise ValueError(f"No {var} members left at {tname} after exclusions")
            expected_n = len(members) - len(excluded)
            expected_excluded_str = ";".join(excluded)
            var_excluded[var] = list(excluded)
            var_n_members[var] = expected_n
            for group in group_names:
                key = (var, tname, group)
                rec = parsed.get(key)
                if rec is None:
                    raise ValueError(f"Missing CSV row for {var} {tname} {group}")
                row_center = [rec["center_lat"], rec["center_lon"], rec["center_pressure"]]
                if center is None:
                    center = row_center
                elif not _centers_match(center, row_center):
                    raise ValueError(f"Inconsistent CSV center metadata at {tname} {var} {group}: "
                                     f"{row_center} vs {center}")
                if rec["source_cycle"] != expected_cycle:
                    raise ValueError(f"CSV source_cycle mismatch at {tname} {var} {group}: "
                                     f"{rec['source_cycle']!r} != {expected_cycle!r}")
                if rec["excluded_members"] != expected_excluded_str:
                    raise ValueError(
                        f"CSV excluded_members mismatch at {tname} {var} {group}: "
                        f"{rec['excluded_members']!r} != {expected_excluded_str!r}")
                if rec["n_members"] != expected_n:
                    raise ValueError(f"CSV n_members mismatch at {tname} {var} {group}: "
                                     f"{rec['n_members']} != {expected_n}")
        summaries[t] = {
            "time": tname,
            "center": center,
            "source_cycle": expected_cycle,
            "excluded_members": var_excluded,
            "n_members": var_n_members,
            "csv_rmse": {
                var: [parsed[(var, tname, g)]["rmse"] for g in group_names]
                for var in VARIABLES
            },
        }
    return summaries, signatures


def input_paths_for_time(root: Path, t: datetime, members: list[str],
                         excluded: dict[str, list[str]]) -> list[Path]:
    if isinstance(excluded, dict):
        excluded_by_var = {var: set(excluded.get(var, ())) for var in VARIABLES}
    else:
        excluded_by_var = {var: set(excluded) for var in VARIABLES}
    paths = [plot_rmse.nr_file(Path(root), t)]
    for exp, filt in GROUPS:
        for member in members:
            if all(member in excluded_by_var[var] for var in VARIABLES):
                continue
            paths.append(plot_rmse.member_file(Path(root), exp, filt, member, t))
    return paths


def _interp_squared_error(x_km: np.ndarray, y_km: np.ndarray,
                          sq_err: np.ndarray) -> np.ndarray:
    out = np.full(_MAP_X.shape, np.nan, dtype=float)
    if sq_err.size < 3:
        return out
    try:
        interp = LinearNDInterpolator(
            np.column_stack((x_km, y_km)), sq_err, fill_value=np.nan)
        vals = np.asarray(interp(_MAP_X, _MAP_Y), dtype=float)
    except QhullError:
        return out
    vals[~_MAP_IN_DISK] = np.nan
    return vals


def _geometry_error(mf: Path, tname: str, expected_shape: tuple[int, ...],
                    lats: np.ndarray, lons: np.ndarray,
                    ref_lats: np.ndarray, ref_lons: np.ndarray) -> str:
    if lats.shape != expected_shape or lons.shape != expected_shape:
        return (f"Geometry mismatch at {tname} for {mf}: expected shape {expected_shape}, "
                f"got lat {lats.shape} lon {lons.shape}")
    if not np.array_equal(lats, ref_lats) or not np.array_equal(lons, ref_lons):
        dlat = np.nanmax(np.abs(lats - ref_lats)) if lats.size else np.nan
        dlon = np.nanmax(np.abs(lons - ref_lons)) if lons.size else np.nan
        return (f"Geometry mismatch at {tname} for {mf}: "
                f"max|dlat|={dlat:.3g}, max|dlon|={dlon:.3g}")
    return ""


def compute_time_arrays(root: Path, t: datetime, summary: dict,
                        members: list[str], inputs_sig: list[list],
                        csv_sig: list[list]) -> dict[str, np.ndarray]:
    root = Path(root)
    tname = plot_rmse.wrf_time_name(t)
    excluded_by_var = {
        var: set(summary["excluded_members"][var]) for var in VARIABLES
    }
    clat, clon, cpres = (float(x) for x in summary["center"])
    if not (np.isfinite(clat) and np.isfinite(clon) and np.isfinite(cpres)):
        raise ValueError(f"Non-finite CSV center at {tname}")

    nrf = plot_rmse.nr_file(root, t)
    nr_lats, nr_lons, nr_fields = plot_rmse.read_fields(nrf, list(VARIABLES))
    for var in VARIABLES:
        if var not in nr_fields:
            raise KeyError(f"NR file missing variable {var}: {nrf}")
        if nr_fields[var].shape != nr_lats.shape:
            raise ValueError(f"NR {var} shape {nr_fields[var].shape} != "
                             f"XLAT shape {nr_lats.shape}: {nrf}")
    interps = {
        var: plot_rmse._nr_interpolator(
            nr_lats, nr_lons, nr_fields[var], clat, clon, var, nrf)
        for var in VARIABLES
    }

    nlat, nlon = _MAP_X.shape
    metrics = np.full((len(VARIABLES), len(GROUPS), 3), np.nan, dtype=float)
    radial = np.full((len(VARIABLES), len(GROUPS), N_RINGS), np.nan, dtype=float)
    maps = np.full((len(VARIABLES), len(GROUPS), nlat, nlon), np.nan, dtype=float)
    member_rmse = np.full((len(VARIABLES), len(GROUPS)), np.nan, dtype=float)

    geom_lats = geom_lons = None
    radius_mask = ring_idx = x_native = y_native = None
    nr_on: dict[str, np.ndarray] = {}
    base_mask: dict[str, np.ndarray] = {}
    var_index = {var: vi for vi, var in enumerate(VARIABLES)}

    for gi, (exp, filt) in enumerate(GROUPS):
        member_rmses = {var: [] for var in VARIABLES}
        member_fields = {var: [] for var in VARIABLES}
        radial_sum = np.zeros((len(VARIABLES), N_RINGS), dtype=float)
        radial_count = np.zeros((len(VARIABLES), N_RINGS), dtype=int)
        for member in members:
            active_vars = [
                var for var in VARIABLES if member not in excluded_by_var[var]
            ]
            if not active_vars:
                continue
            mf = plot_rmse.member_file(root, exp, filt, member, t)
            lats, lons, fields = plot_rmse.read_fields(mf, active_vars)
            if geom_lats is None:
                if not (np.isfinite(lats).all() and np.isfinite(lons).all()):
                    raise ValueError(f"Non-finite geometry in {mf}")
                geom_lats, geom_lons = lats, lons
                dist_km = plot_rmse.latlon_distance_km(lats, lons, clat, clon)
                radius_mask = dist_km <= plot_rmse.INNER_RADIUS_KM
                ring_idx = ring_indices(dist_km)
                x_native, y_native = relative_km(lats, lons, clat, clon)
                nr_on = {
                    var: np.asarray(interps[var](geom_lons, geom_lats), dtype=float)
                    for var in VARIABLES
                }
                base_mask = {
                    var: radius_mask & np.isfinite(nr_on[var]) for var in VARIABLES
                }
            else:
                err = _geometry_error(mf, tname, geom_lats.shape, lats, lons,
                                      geom_lats, geom_lons)
                if err:
                    raise ValueError(err)
            for var in active_vars:
                vi = var_index[var]
                if var not in fields:
                    raise KeyError(f"Member file missing variable {var}: {mf}")
                vals = fields[var]
                if vals.shape != geom_lats.shape:
                    raise ValueError(f"Member {var} shape {vals.shape} != "
                                     f"XLAT shape {geom_lats.shape}: {mf}")
                base = base_mask[var]
                npts = int(base.sum())
                if npts == 0:
                    raise ValueError(
                        f"No valid {var} grid points within "
                        f"{plot_rmse.INNER_RADIUS_KM:g} km: {mf}")
                bad = base & ~np.isfinite(vals)
                if np.any(bad):
                    raise ValueError(
                        f"Unexpected non-finite {var} data at {int(bad.sum())} valid "
                        f"grid points within {plot_rmse.INNER_RADIUS_KM:g} km: {mf}")
                mask = base
                rmse = plot_rmse.spatial_rmse(vals, nr_on[var], mask)
                member_rmses[var].append(rmse)
                member_fields[var].append(np.asarray(vals[mask], dtype=float))

                for k in range(N_RINGS):
                    rmask = mask & (ring_idx == k)
                    if np.any(rmask):
                        rval = plot_rmse.spatial_rmse(vals, nr_on[var], rmask)
                        if np.isfinite(rval):
                            radial_sum[vi, k] += rval
                            radial_count[vi, k] += 1


        for vi, var in enumerate(VARIABLES):
            rmses = np.asarray(member_rmses[var], dtype=float)
            finite = np.isfinite(rmses)
            count = int(finite.sum())
            mean_rmse = float(np.mean(rmses[finite])) if count else np.nan
            member_rmse[vi, gi] = mean_rmse
            expected_count = int(summary["n_members"][var])
            if len(rmses) != expected_count or count != expected_count:
                raise ValueError(f"Member count mismatch for {var} {tname} {GROUPS[gi]}: "
                                 f"computed {count} of {len(rmses)}, "
                                 f"CSV metadata {expected_count}")
            ref = float(summary["csv_rmse"][var][gi])
            diff = abs(mean_rmse - ref)
            if not (np.isfinite(mean_rmse) and np.isfinite(ref)) or diff > RMSE_TOL_K:
                raise ValueError(
                    f"RMSE mismatch for {var} {tname} {GROUPS[gi]}: "
                    f"computed {mean_rmse!r}, CSV {ref!r}, |diff|={diff!r} > {RMSE_TOL_K}")

            radial[vi, gi] = np.where(
                radial_count[vi] > 0,
                radial_sum[vi] / np.maximum(radial_count[vi], 1), np.nan)
            mask = base_mask[var]
            npts = int(mask.sum())
            if count > 0 and npts >= 3:
                stack = np.stack(member_fields[var], axis=0)
                avg_sq = np.mean((stack - nr_on[var][mask]) ** 2, axis=0)
                maps[vi, gi] = _interp_squared_error(
                    x_native[mask], y_native[mask], avg_sq)

            if member_fields[var]:
                stack = np.stack(member_fields[var], axis=0)
                common = np.all(np.isfinite(stack), axis=0)
                if np.any(common):
                    obs = nr_on[var][base_mask[var]][common]
                    metrics[vi, gi] = ensemble_metrics(stack[:, common], obs)

    metadata = {
        "cache_version": CACHE_VERSION,
        "time": tname,
        "center": [clat, clon, cpres],
        "source_cycle": summary["source_cycle"],
        "variables": list(VARIABLES),
        "groups": [list(g) for g in GROUPS],
        "members": list(members),
        "excluded_members": {
            var: list(summary["excluded_members"][var]) for var in VARIABLES
        },
        "n_members": {
            var: int(summary["n_members"][var]) for var in VARIABLES
        },
        "inputs": inputs_sig,
        "csv_inputs": csv_sig,
    }
    return {
        "time": np.array(tname),
        "metrics": metrics,
        "radial": radial,
        "maps": maps,
        "member_rmse": member_rmse,
        "metadata": np.array(json.dumps(metadata, sort_keys=True, separators=(",", ":"))),
    }


def save_cache_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _scalar_str(arr: np.ndarray) -> str:
    if arr.shape != ():
        raise ValueError("expected scalar string")
    value = arr.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _cache_is_valid(path: Path, tname: str, summary: dict, members: list[str],
                    inputs_sig: list[list], csv_sig: list[list]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if any(key not in z.files for key in CACHE_KEYS):
                return False
            if _scalar_str(z["time"]) != tname:
                return False
            metrics = z["metrics"]
            radial = z["radial"]
            maps = z["maps"]
            member_rmse = z["member_rmse"]
            meta = json.loads(_scalar_str(z["metadata"]))
    except Exception:
        return False
    if metrics.shape != (2, 6, 3) or radial.shape != (2, 6, N_RINGS):
        return False
    if maps.shape != (2, 6, _MAP_X.shape[0], _MAP_X.shape[1]):
        return False
    if member_rmse.shape != (2, 6):
        return False
    if meta.get("cache_version") != CACHE_VERSION:
        return False
    if meta.get("time") != tname:
        return False
    if meta.get("variables") != list(VARIABLES):
        return False
    if meta.get("groups") != [list(g) for g in GROUPS]:
        return False
    if meta.get("members") != list(members):
        return False
    expected_excluded = {
        var: list(summary["excluded_members"][var]) for var in VARIABLES
    }
    if meta.get("excluded_members") != expected_excluded:
        return False
    expected_counts = {
        var: int(summary["n_members"][var]) for var in VARIABLES
    }
    if meta.get("n_members") != expected_counts:
        return False
    if meta.get("source_cycle") != summary["source_cycle"]:
        return False
    cached_center = meta.get("center")
    if not isinstance(cached_center, list) or len(cached_center) != 3:
        return False
    if not _centers_match([float(x) for x in cached_center],
                          [float(x) for x in summary["center"]]):
        return False
    if meta.get("inputs") != inputs_sig or meta.get("csv_inputs") != csv_sig:
        return False
    for vi, var in enumerate(VARIABLES):
        for gi in range(len(GROUPS)):
            cached = float(member_rmse[vi, gi])
            ref = float(summary["csv_rmse"][var][gi])
            if not (np.isfinite(cached) and np.isfinite(ref)):
                return False
            if abs(cached - ref) > RMSE_TOL_K:
                return False
    return True


def process_time(root: Path, t: datetime, summary: dict, cache_dir: Path,
                 csv_sig: list[list], members: list[str]) -> dict:
    root = Path(root)
    cache_dir = Path(cache_dir)
    members = list(members)
    tname = plot_rmse.wrf_time_name(t)
    if summary.get("time") != tname:
        raise ValueError(f"CSV summary time mismatch: {summary.get('time')!r} != {tname!r}")
    excluded_by_var = {}
    for var in VARIABLES:
        excluded = list(summary["excluded_members"][var])
        if excluded != sorted(set(excluded)):
            raise ValueError(f"Invalid excluded member metadata for {var} at {tname}: "
                             f"{excluded}")
        if set(excluded) - set(members):
            raise ValueError(f"Unknown excluded members for {var} at {tname}: "
                             f"{sorted(set(excluded) - set(members))}")
        expected_n = len(members) - len(excluded)
        if int(summary["n_members"][var]) != expected_n:
            raise ValueError(f"n_members metadata mismatch for {var} at {tname}: "
                             f"{summary['n_members'][var]} != {expected_n}")
        excluded_by_var[var] = excluded
    paths = input_paths_for_time(root, t, members, excluded_by_var)
    inputs_sig = _file_signature(paths)
    cache_path = cache_dir / f"{t.strftime('%H%M')}.npz"
    if _cache_is_valid(cache_path, tname, summary, members, inputs_sig, csv_sig):
        return {"time": tname, "status": "hit"}
    arrays = compute_time_arrays(
        root, t, summary, members, inputs_sig, csv_sig)
    save_cache_atomic(cache_path, arrays)
    return {"time": tname, "status": "computed"}


def process_job(job: tuple) -> dict:
    return process_time(*job)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    times = expected_times()
    members = list(plot_rmse.MEMBERS)
    summaries, csv_sig = load_csv_summary(
        args.csv_dir, times=times, members=members)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (args.root, t, summaries[t], args.cache_dir, csv_sig, tuple(members))
        for t in times
    ]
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
                print(f"Done {tname} ({i}/{len(times)}): {res['status']}", flush=True)


if __name__ == "__main__":
    main()
