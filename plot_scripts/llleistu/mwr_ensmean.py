#!/usr/bin/env python3
"""Extract ensemble-mean-field MWR T2/TSK metrics on top of mwr_ocean_v1 caches."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_ocean
import plot_rmse

ENSMEAN_CACHE_VERSION = "mwr_ensmean_v1"
CACHE_KEYS = ("time", "ensmean_rmse", "radial", "maps", "metadata")
RMSE_MATCH_TOL = 1e-7
MAP_SHAPE = mwr_cache._MAP_X.shape


def _check_old_support(meta: dict, path: Path) -> dict:
    support = meta.get("support")
    if not isinstance(support, dict):
        raise ValueError(f"{path}: missing support metadata")
    values = {}
    for key in ("n_original", "n_common", "removed"):
        val = support.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{path}: invalid support {key}={val!r}")
        values[key] = val
    mode = support.get("mode")
    if mode not in ("reuse", "recompute"):
        raise ValueError(f"{path}: invalid support mode {mode!r}")
    n_orig, n_common, removed = (values["n_original"], values["n_common"],
                                 values["removed"])
    if n_orig <= 0 or n_common <= 0 or removed < 0 or removed != n_orig - n_common:
        raise ValueError(f"{path}: inconsistent support {values}")
    if mode != ("reuse" if removed == 0 else "recompute"):
        raise ValueError(f"{path}: support mode mismatch {values} mode={mode!r}")
    return {**values, "mode": mode}


def _load_old_ocean(path: Path, tname: str, summary: dict, members: list[str],
                    inputs_sig: list[list]) -> dict:
    """Validate an existing mwr_ocean_v1 cache and return arrays/meta/support."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Old mwr_ocean_v1 NPZ missing for {tname}: {path}")
    try:
        arrays: dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as z:
            if any(key not in z.files for key in mwr_cache.CACHE_KEYS):
                raise ValueError(f"missing cache keys in {path}")
            for key in mwr_cache.CACHE_KEYS:
                arrays[key] = np.asarray(z[key])
        if mwr_cache._scalar_str(arrays["time"]) != tname:
            raise ValueError(f"{path}: time mismatch")
        meta = json.loads(mwr_cache._scalar_str(arrays["metadata"]))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Old mwr_ocean_v1 NPZ unreadable for {tname}: {path}") from exc
    metrics = np.asarray(arrays["metrics"], dtype=float)
    radial = np.asarray(arrays["radial"], dtype=float)
    maps = np.asarray(arrays["maps"], dtype=float)
    member_rmse = np.asarray(arrays["member_rmse"], dtype=float)
    if metrics.shape != (2, len(mwr_cache.GROUPS), 3):
        raise ValueError(f"{path}: metrics shape {metrics.shape}")
    if radial.shape != (2, len(mwr_cache.GROUPS), mwr_cache.N_RINGS):
        raise ValueError(f"{path}: radial shape {radial.shape}")
    if maps.shape != (2, len(mwr_cache.GROUPS)) + MAP_SHAPE:
        raise ValueError(f"{path}: maps shape {maps.shape}")
    if member_rmse.shape != (2, len(mwr_cache.GROUPS)):
        raise ValueError(f"{path}: member_rmse shape {member_rmse.shape}")
    if meta.get("cache_version") != mwr_ocean.OCEAN_CACHE_VERSION:
        raise ValueError(f"{path}: cache_version {meta.get('cache_version')!r}")
    if meta.get("time") != tname:
        raise ValueError(f"{path}: metadata time {meta.get('time')!r} != {tname}")
    if meta.get("variables") != list(mwr_cache.VARIABLES):
        raise ValueError(f"{path}: variables mismatch")
    if meta.get("groups") != [list(g) for g in mwr_cache.GROUPS]:
        raise ValueError(f"{path}: group order mismatch")
    if meta.get("members") != list(members):
        raise ValueError(f"{path}: members mismatch")
    expected_excluded = {var: list(summary["excluded_members"][var])
                         for var in mwr_cache.VARIABLES}
    if meta.get("excluded_members") != expected_excluded:
        raise ValueError(f"{path}: excluded_members mismatch")
    expected_counts = {var: int(summary["n_members"][var])
                       for var in mwr_cache.VARIABLES}
    if meta.get("n_members") != expected_counts:
        raise ValueError(f"{path}: n_members mismatch")
    if meta.get("source_cycle") != summary["source_cycle"]:
        raise ValueError(f"{path}: source_cycle mismatch")
    cached_center = meta.get("center")
    if not isinstance(cached_center, list) or len(cached_center) != 3:
        raise ValueError(f"{path}: invalid center metadata")
    if not mwr_cache._centers_match([float(x) for x in cached_center],
                                    [float(x) for x in summary["center"]]):
        raise ValueError(f"{path}: center mismatch")
    if meta.get("land_epsilon") != mwr_ocean.LAND_EPS:
        raise ValueError(f"{path}: land_epsilon mismatch")
    support = _check_old_support(meta, path)
    if meta.get("inputs") != inputs_sig:
        raise ValueError(f"Old cache input signature mismatch for {tname}: {path}")
    arrays["metrics"] = metrics
    return {
        "arrays": arrays,
        "meta": meta,
        "support": support,
        "old_cache_sig": mwr_cache._file_signature([path]),
    }


def _cache_is_valid(path: Path, tname: str, summary: dict, members: list[str],
                    inputs_sig: list[list], csv_sig: list[list],
                    old_cache_sig: list[list], old_arrays: dict,
                    support: dict) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if any(key not in z.files for key in CACHE_KEYS):
                return False
            if mwr_cache._scalar_str(z["time"]) != tname:
                return False
            ensmean = np.asarray(z["ensmean_rmse"], dtype=float)
            radial = np.asarray(z["radial"], dtype=float)
            maps = np.asarray(z["maps"], dtype=float)
            meta = json.loads(mwr_cache._scalar_str(z["metadata"]))
    except Exception:
        return False
    n_groups = len(mwr_cache.GROUPS)
    if ensmean.shape != (2, n_groups) or radial.shape != (2, n_groups, mwr_cache.N_RINGS):
        return False
    if maps.shape != (2, n_groups) + MAP_SHAPE:
        return False
    if meta.get("cache_version") != ENSMEAN_CACHE_VERSION:
        return False
    if meta.get("time") != tname:
        return False
    if meta.get("variables") != list(mwr_cache.VARIABLES):
        return False
    if meta.get("groups") != [list(g) for g in mwr_cache.GROUPS]:
        return False
    if meta.get("members") != list(members):
        return False
    expected_excluded = {var: list(summary["excluded_members"][var])
                         for var in mwr_cache.VARIABLES}
    if meta.get("excluded_members") != expected_excluded:
        return False
    expected_counts = {var: int(summary["n_members"][var])
                       for var in mwr_cache.VARIABLES}
    if meta.get("n_members") != expected_counts:
        return False
    if meta.get("source_cycle") != summary["source_cycle"]:
        return False
    cached_center = meta.get("center")
    if not isinstance(cached_center, list) or len(cached_center) != 3:
        return False
    if not mwr_cache._centers_match([float(x) for x in cached_center],
                                    [float(x) for x in summary["center"]]):
        return False
    if meta.get("inputs") != inputs_sig or meta.get("csv_inputs") != csv_sig:
        return False
    if meta.get("ocean_cache") != old_cache_sig:
        return False
    if meta.get("support") != support:
        return False
    old_metrics = np.asarray(old_arrays["metrics"], dtype=float)[:, :, 0]
    if ensmean.shape != old_metrics.shape:
        return False
    for vi in range(ensmean.shape[0]):
        for gi in range(ensmean.shape[1]):
            cached = float(ensmean[vi, gi])
            ref = float(old_metrics[vi, gi])
            if not (np.isfinite(cached) and np.isfinite(ref)):
                return False
            if abs(cached - ref) > RMSE_MATCH_TOL:
                return False
    return True


def compute_time_arrays(root: Path, t: datetime, summary: dict,
                        members: list[str], inputs_sig: list[list],
                        csv_sig: list[list], old_arrays: dict,
                        support: dict, old_cache_sig: list[list]) -> dict:
    root = Path(root)
    tname = plot_rmse.wrf_time_name(t)
    clat, clon, cpres = (float(x) for x in summary["center"])
    groups = mwr_cache.GROUPS
    n_groups = len(groups)
    need_mask = int(support["removed"]) > 0
    excluded_by_var = {
        var: set(summary["excluded_members"][var]) for var in mwr_cache.VARIABLES
    }

    nrf = plot_rmse.nr_file(root, t)
    nr_lats, nr_lons, nr_fields = plot_rmse.read_fields(
        nrf, ["T2", "TSK", "LANDMASK"])
    for var in ("T2", "TSK", "LANDMASK"):
        if var not in nr_fields:
            raise KeyError(f"NR file missing variable {var}: {nrf}")
        if nr_fields[var].shape != nr_lats.shape:
            raise ValueError(f"NR {var} shape {nr_fields[var].shape} != "
                             f"XLAT shape {nr_lats.shape}: {nrf}")
    interp_t2 = plot_rmse._nr_interpolator(
        nr_lats, nr_lons, nr_fields["T2"], clat, clon, "T2", nrf)
    interp_tsk = mwr_ocean._nr_tsk_land_interpolator(
        nr_lats, nr_lons, nr_fields["TSK"], nr_fields["LANDMASK"], clat, clon, nrf)

    geom_lats = geom_lons = None
    radius_mask = ring_idx = x_native = y_native = None
    nr_on: dict[str, np.ndarray] = {}
    t2_base = tsk_orig = tsk_common = None
    sums = counts = None

    for gi, (exp, filt) in enumerate(groups):
        for member in members:
            active_vars = [var for var in mwr_cache.VARIABLES
                           if member not in excluded_by_var[var]]
            if not active_vars:
                continue
            mf = plot_rmse.member_file(root, exp, filt, member, t)
            read_vars = list(active_vars)
            if need_mask and "TSK" in active_vars:
                read_vars.append("LANDMASK")
            lats, lons, fields = plot_rmse.read_fields(mf, read_vars)
            if geom_lats is None:
                if not (np.isfinite(lats).all() and np.isfinite(lons).all()):
                    raise ValueError(f"Non-finite geometry in {mf}")
                geom_lats, geom_lons = lats, lons
                dist_km = plot_rmse.latlon_distance_km(lats, lons, clat, clon)
                radius_mask = dist_km <= plot_rmse.INNER_RADIUS_KM
                ring_idx = mwr_cache.ring_indices(dist_km)
                x_native, y_native = mwr_cache.relative_km(lats, lons, clat, clon)
                t2_on = np.asarray(interp_t2(geom_lons, geom_lats), dtype=float)
                if t2_on.shape != geom_lats.shape:
                    raise ValueError(f"Unexpected NR T2 interpolation shape "
                                     f"{t2_on.shape} for {nrf}")
                res = np.asarray(interp_tsk(geom_lons, geom_lats), dtype=float)
                if res.shape != geom_lats.shape + (2,):
                    raise ValueError(f"Unexpected NR TSK interpolation shape "
                                     f"{res.shape} for {nrf}")
                nr_on = {"T2": t2_on, "TSK": res[..., 0]}
                nr_ocean = mwr_ocean.nr_ocean_mask(res[..., 0], res[..., 1])
                t2_base = radius_mask & np.isfinite(t2_on)
                tsk_orig = radius_mask & np.isfinite(res[..., 0])
                n_orig = int(tsk_orig.sum())
                if int(t2_base.sum()) == 0:
                    raise ValueError(
                        f"No valid T2 grid points within "
                        f"{plot_rmse.INNER_RADIUS_KM:g} km: {nrf}")
                if n_orig == 0:
                    raise ValueError(
                        f"No valid TSK grid points within "
                        f"{plot_rmse.INNER_RADIUS_KM:g} km: {nrf}")
                if n_orig != int(support["n_original"]):
                    raise ValueError(
                        f"TSK original support mismatch at {tname}: computed "
                        f"{n_orig}, cached {support['n_original']}")
                tsk_common = (tsk_orig & nr_ocean) if need_mask else tsk_orig.copy()
                sums = {g: {v: np.zeros(geom_lats.shape, dtype=np.float64)
                            for v in mwr_cache.VARIABLES} for g in range(n_groups)}
                counts = {g: {v: 0 for v in mwr_cache.VARIABLES}
                          for g in range(n_groups)}
            else:
                err = mwr_cache._geometry_error(
                    mf, tname, geom_lats.shape, lats, lons, geom_lats, geom_lons)
                if err:
                    raise ValueError(err)
            for var in active_vars:
                if var not in fields:
                    raise KeyError(f"Member file missing variable {var}: {mf}")
                vals = np.asarray(fields[var], dtype=float)
                if vals.shape != geom_lats.shape:
                    raise ValueError(f"Member {var} shape {vals.shape} != "
                                     f"XLAT shape {geom_lats.shape}: {mf}")
                mask = t2_base if var == "T2" else tsk_orig
                bad = mask & ~np.isfinite(vals)
                if np.any(bad):
                    raise ValueError(
                        f"Unexpected non-finite {var} data at {int(bad.sum())} valid "
                        f"grid points within {plot_rmse.INNER_RADIUS_KM:g} km: {mf}")
                sums[gi][var] += vals
                counts[gi][var] += 1
            if need_mask and "TSK" in active_vars:
                lm = np.asarray(fields["LANDMASK"], dtype=float)
                if lm.shape != geom_lats.shape:
                    raise ValueError(f"LANDMASK shape {lm.shape} != member grid shape "
                                     f"{geom_lats.shape}: {mf}")
                tsk_common &= np.isfinite(lm) & (lm == 0.0)

    if geom_lats is None:
        raise ValueError(f"No active member files at {tname}")
    n_orig = int(tsk_orig.sum())
    n_common = int(tsk_common.sum())
    if need_mask:
        if n_common == 0:
            raise ValueError(f"No common ocean TSK grid points at {tname}")
        if (n_orig != int(support["n_original"])
                or n_common != int(support["n_common"])
                or n_orig - n_common != int(support["removed"])):
            raise ValueError(
                f"TSK support mismatch at {tname}: computed n_original={n_orig}, "
                f"n_common={n_common}, cached {support}")
        tsk_support = tsk_common
        support_out = {
            "n_original": n_orig,
            "n_common": n_common,
            "removed": n_orig - n_common,
            "mode": "recompute",
        }
    else:
        tsk_common = tsk_orig
        n_common = n_orig
        if (n_orig != int(support["n_original"])
                or n_common != int(support["n_common"])):
            raise ValueError(
                f"TSK reuse support mismatch at {tname}: computed "
                f"n_original={n_orig}, n_common={n_common}, cached {support}")
        tsk_support = tsk_orig
        support_out = {
            "n_original": n_orig,
            "n_common": n_common,
            "removed": 0,
            "mode": "reuse",
        }

    for gi in range(n_groups):
        for var in mwr_cache.VARIABLES:
            expected_count = int(summary["n_members"][var])
            if counts[gi][var] != expected_count:
                raise ValueError(
                    f"Member count mismatch for {var} {tname} {groups[gi]}: "
                    f"computed {counts[gi][var]}, CSV metadata {expected_count}")

    nlat, nlon = mwr_cache._MAP_X.shape
    ensmean_rmse = np.full((len(mwr_cache.VARIABLES), n_groups), np.nan, dtype=float)
    radial = np.full((len(mwr_cache.VARIABLES), n_groups, mwr_cache.N_RINGS),
                     np.nan, dtype=float)
    maps = np.full((len(mwr_cache.VARIABLES), n_groups, nlat, nlon),
                   np.nan, dtype=float)
    support_masks = {"T2": t2_base, "TSK": tsk_support}
    old_metrics = np.asarray(old_arrays["metrics"], dtype=float)
    x_tsk_orig = x_native[tsk_orig]
    y_tsk_orig = y_native[tsk_orig]
    common_in_orig = tsk_support[tsk_orig]

    for vi, var in enumerate(mwr_cache.VARIABLES):
        support_mask = support_masks[var]
        if not np.any(support_mask):
            raise ValueError(f"No valid {var} support grid points at {tname}")
        nr_var = nr_on[var]
        for gi, (exp, filt) in enumerate(groups):
            mean_field = sums[gi][var] / float(counts[gi][var])
            sq_err = (mean_field - nr_var) ** 2
            rmse = float(np.sqrt(np.mean(sq_err[support_mask])))
            old_ref = float(old_metrics[vi, gi, 0])
            diff = abs(rmse - old_ref)
            if not (np.isfinite(rmse) and np.isfinite(old_ref)) or diff > RMSE_MATCH_TOL:
                raise ValueError(
                    f"Ensemble-mean RMSE mismatch for {var} {tname} {groups[gi]}: "
                    f"computed {rmse!r}, cached {old_ref!r}, |diff|={diff!r} > "
                    f"{RMSE_MATCH_TOL}")
            ensmean_rmse[vi, gi] = old_ref
            for k in range(mwr_cache.N_RINGS):
                rmask = support_mask & (ring_idx == k)
                if np.any(rmask):
                    radial[vi, gi, k] = float(np.sqrt(np.mean(sq_err[rmask])))
            if var == "T2":
                maps[vi, gi] = mwr_cache._interp_squared_error(
                    x_native[t2_base], y_native[t2_base], sq_err[t2_base])
            elif n_orig >= 3:
                sq_full = np.full(n_orig, np.nan, dtype=float)
                sq_full[common_in_orig] = sq_err[tsk_orig][common_in_orig]
                maps[vi, gi] = mwr_cache._interp_squared_error(
                    x_tsk_orig, y_tsk_orig, sq_full)

    metadata = {
        "cache_version": ENSMEAN_CACHE_VERSION,
        "time": tname,
        "center": [clat, clon, cpres],
        "source_cycle": summary["source_cycle"],
        "variables": list(mwr_cache.VARIABLES),
        "groups": [list(g) for g in groups],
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
        "ocean_cache": old_cache_sig,
        "support": support_out,
    }
    return {
        "time": np.array(tname),
        "ensmean_rmse": ensmean_rmse,
        "radial": radial,
        "maps": maps,
        "metadata": np.array(json.dumps(
            metadata, sort_keys=True, separators=(",", ":"))),
    }


def process_time(root: Path, t: datetime, summary: dict, out_cache_dir: Path,
                 ocean_dir: Path, csv_sig: list[list],
                 members: list[str]) -> dict:
    root = Path(root)
    out_cache_dir = Path(out_cache_dir)
    ocean_dir = Path(ocean_dir)
    members = list(members)
    tname = plot_rmse.wrf_time_name(t)
    mwr_ocean._validate_summary(tname, summary, members)
    excluded_by_var = {
        var: list(summary["excluded_members"][var]) for var in mwr_cache.VARIABLES
    }
    input_paths = mwr_cache.input_paths_for_time(root, t, members, excluded_by_var)
    inputs_sig = mwr_cache._file_signature(input_paths)
    old_path = ocean_dir / "cache" / f"{t.strftime('%H%M')}.npz"
    new_path = out_cache_dir / f"{t.strftime('%H%M')}.npz"
    if new_path.resolve() == old_path.resolve():
        raise ValueError(f"New cache path must be distinct from old cache: {new_path}")
    old = _load_old_ocean(old_path, tname, summary, members, inputs_sig)
    if _cache_is_valid(new_path, tname, summary, members, inputs_sig, csv_sig,
                       old["old_cache_sig"], old["arrays"], old["support"]):
        return {"time": tname, "status": "hit"}
    arrays = compute_time_arrays(
        root, t, summary, members, inputs_sig, csv_sig,
        old["arrays"], old["support"], old["old_cache_sig"])
    mwr_cache.save_cache_atomic(new_path, arrays)
    return {"time": tname, "status": "computed"}


def process_job(job: tuple) -> dict:
    return process_time(*job)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--ocean-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    root = Path(args.root)
    ocean_dir = Path(args.ocean_dir)
    out_dir = Path(args.out_dir)
    old_cache_dir = ocean_dir / "cache"
    out_res = out_dir.resolve()
    for label, path in (("root", root), ("ocean-dir", ocean_dir),
                        ("ocean-cache", old_cache_dir)):
        if out_res == path.resolve():
            parser.error(f"--out-dir must be separate from --{label}")
    if (out_dir / "cache").resolve() == old_cache_dir.resolve():
        parser.error("--out-dir/cache must be separate from --ocean-dir/cache")

    times = mwr_cache.expected_times()
    members = list(plot_rmse.MEMBERS)
    summaries, csv_sig = mwr_cache.load_csv_summary(
        ocean_dir, times=times, members=members)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (root, t, summaries[t], cache_dir, ocean_dir, csv_sig, tuple(members))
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
