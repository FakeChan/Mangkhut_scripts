#!/usr/bin/env python3
"""Plot 150 km mean-member HFX spatial RMSE vs NR and improvement vs uncoupled EAKF."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_cycle_rmse_times import (
    EXP_COLORS,
    FILTER_LINESTYLES,
    FILTER_MARKERS,
    build_times,
    latlon_distance_km,
    read_nr_tc_center,
    spatial_rmse,
    wrf_time_name,
)

ROOT = Path("/ldata7/llleistu/kcfu/tc_mangkhut")
EXPERIMENTS = ["oceanAssim0Run0", "oceanAssim0Run1", "oceanAssim1Run1"]
FILTERS = ["EAKF", "QCF_RHF"]
BASELINE = ("oceanAssim0Run0", "EAKF")
MEMBERS = [f"{i:03d}" for i in range(1, 51)]
BASE_TIME = datetime(2018, 9, 10, 0, 0)
INNER_RADIUS_KM = 150.0
NR_BUFFER_KM = 250.0
VARIABLE = "HFX"
VARIABLE_SPECS = {
    "HFX": {"unit": "W m-2", "rmse_col": "rmse_w_m2", "baseline_col": "baseline_rmse_w_m2"},
    "TSK": {"unit": "K", "rmse_col": "rmse_k", "baseline_col": "baseline_rmse_k"},
    "T2": {"unit": "K", "rmse_col": "rmse_k", "baseline_col": "baseline_rmse_k"},
}


def cycle_dir_for_time(t: datetime) -> str:
    hours = int((t - BASE_TIME).total_seconds() // (3 * 3600))
    start = BASE_TIME + timedelta(hours=3 * hours)
    # 03/06/09 UTC are cycle starts: use the previous cycle's final wrfout as prior.
    if t == start and start > BASE_TIME:
        start -= timedelta(hours=3)
    return f"{start.day:02d}_{start.hour:02d}_00"


def member_file(root: Path, exp: str, filt: str, member: str, t: datetime) -> Path:
    return root / exp / filt / "wrfout" / cycle_dir_for_time(t) / member / f"wrfout_d02_{wrf_time_name(t)}"


def nr_file(root: Path, t: datetime) -> Path:
    return root / "NR_wrfout" / "2domain" / f"wrfout_d02_{wrf_time_name(t)}"


def read_fields(path: Path, variables: Sequence[str]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    def _load(nc: Dataset, name: str) -> np.ndarray:
        arr = np.ma.asarray(nc.variables[name][0], dtype=float)
        return np.asarray(np.ma.filled(arr, np.nan), dtype=float)

    with Dataset(path) as nc:
        lats = _load(nc, "XLAT")
        lons = _load(nc, "XLONG")
        values = {name: _load(nc, name) for name in variables}
    return lats, lons, values


def read_field(path: Path, variable: str = VARIABLE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lats, lons, values = read_fields(path, [variable])
    return lats, lons, values[variable]


def _nr_interpolator(lats: np.ndarray, lons: np.ndarray, values: np.ndarray,
                     center_lat: float, center_lon: float,
                     variable: str, path: Path) -> LinearNDInterpolator:
    sel = latlon_distance_km(lats, lons, center_lat, center_lon) <= NR_BUFFER_KM
    pts = np.column_stack((lons[sel], lats[sel]))
    vals = values[sel]
    ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
    if ok.sum() < 3:
        raise ValueError(f"Not enough NR {variable} points within {NR_BUFFER_KM} km: {path}")
    return LinearNDInterpolator(pts[ok], vals[ok], fill_value=np.nan)


def build_nr_interpolator(path: Path, center_lat: float, center_lon: float,
                          variable: str = VARIABLE) -> LinearNDInterpolator:
    lats, lons, values = read_field(path, variable)
    return _nr_interpolator(lats, lons, values, center_lat, center_lon, variable, path)


def parse_exclude_member_at(specs: Sequence[str]) -> dict[datetime, tuple[str, ...]]:
    excluded: dict[datetime, set[str]] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"invalid --exclude-member-at (expected TIME=MEMBER): {spec}")
        time_str, member = (part.strip() for part in spec.split("=", 1))
        if not time_str or not member:
            raise ValueError(f"invalid --exclude-member-at (empty time or member): {spec}")
        try:
            t = datetime.strptime(time_str, "%Y-%m-%d_%H:%M:%S")
        except ValueError as exc:
            raise ValueError(f"invalid time in --exclude-member-at: {spec}") from exc
        if member not in MEMBERS:
            raise ValueError(f"unknown member in --exclude-member-at: {spec}")
        excluded.setdefault(t, set()).add(member)
    result: dict[datetime, tuple[str, ...]] = {}
    for t, members in excluded.items():
        if not members or members >= set(MEMBERS):
            raise ValueError(
                f"exclusion set for {wrf_time_name(t)} is empty or excludes all members")
        result[t] = tuple(sorted(members))
    return result


def evaluate_time_variables(root: Path, t: datetime, variables: Sequence[str],
                            excluded_members: Sequence[str] = ()) -> dict[str, list[dict]]:
    variables = list(dict.fromkeys(variables))
    for var in variables:
        if var not in VARIABLE_SPECS:
            raise ValueError(f"Unsupported variable: {var}")
    excluded = set(excluded_members)
    if excluded - set(MEMBERS):
        raise ValueError(
            f"Unknown excluded members for {wrf_time_name(t)}: {sorted(excluded - set(MEMBERS))}")
    if excluded >= set(MEMBERS):
        raise ValueError(f"No members left for {wrf_time_name(t)} after exclusions")

    nrf = nr_file(root, t)
    clat, clon, cpres = read_nr_tc_center(nrf)
    nr_lats, nr_lons, nr_values = read_fields(nrf, variables)
    interps = {
        var: _nr_interpolator(nr_lats, nr_lons, nr_values[var],
                              clat, clon, var, nrf)
        for var in variables
    }
    geom_cache: dict[tuple, tuple] = {}
    nr_cache: dict[tuple, tuple] = {}
    source_cycle = cycle_dir_for_time(t)
    records: dict[str, list[dict]] = {var: [] for var in variables}

    for exp in EXPERIMENTS:
        for filt in FILTERS:
            stats = {var: {"rmses": [], "points": []} for var in variables}
            for mem in MEMBERS:
                if mem in excluded:
                    continue
                mf = member_file(root, exp, filt, mem, t)
                if not mf.exists():
                    raise FileNotFoundError(mf)
                lats, lons, vals_by_var = read_fields(mf, variables)
                key = (lats.shape, float(lats[0, 0]), float(lats[-1, -1]),
                       float(lons[0, 0]), float(lons[-1, -1]))
                hit = geom_cache.get(key)
                if hit is not None and np.array_equal(hit[0], lats) and np.array_equal(hit[1], lons):
                    radius_mask = hit[2]
                else:
                    radius_mask = latlon_distance_km(lats, lons, clat, clon) <= INNER_RADIUS_KM
                    geom_cache[key] = (lats, lons, radius_mask)
                for var in variables:
                    nhit = nr_cache.get((var, key))
                    if nhit is not None and np.array_equal(nhit[0], lats) and np.array_equal(nhit[1], lons):
                        nr_on = nhit[2]
                    else:
                        nr_on = np.asarray(interps[var](lons, lats), dtype=float)
                        nr_cache[(var, key)] = (lats, lons, nr_on)
                    vals = vals_by_var[var]
                    grid_mask = radius_mask & np.isfinite(nr_on)
                    mask = grid_mask & np.isfinite(vals)
                    n = int(mask.sum())
                    if n == 0:
                        raise ValueError(
                            f"No valid {var} grid points within {INNER_RADIUS_KM:g} km: {mf}")
                    stats[var]["points"].append(n)
                    stats[var]["rmses"].append(spatial_rmse(vals, nr_on, mask))

            for var in variables:
                rmse_col = VARIABLE_SPECS[var]["rmse_col"]
                rmses = stats[var]["rmses"]
                points = stats[var]["points"]
                finite = np.isfinite(rmses)
                mean_rmse = float(np.mean(np.asarray(rmses)[finite])) if finite.any() else np.nan
                records[var].append({
                    "time": wrf_time_name(t),
                    "experiment": exp,
                    "filter": filt,
                    "center_lat": clat,
                    "center_lon": clon,
                    "center_pressure": cpres,
                    "n_members": int(finite.sum()),
                    "excluded_members": ";".join(sorted(excluded)),
                    "mean_points": float(np.mean(points)) if points else np.nan,
                    rmse_col: mean_rmse,
                    "source_cycle": source_cycle,
                })

    for var in variables:
        spec = VARIABLE_SPECS[var]
        rmse_col, baseline_col = spec["rmse_col"], spec["baseline_col"]
        recs = records[var]
        base_rmse = next(r[rmse_col] for r in recs
                         if (r["experiment"], r["filter"]) == BASELINE)
        for r in recs:
            val = r[rmse_col]
            r[baseline_col] = base_rmse
            if np.isfinite(base_rmse) and base_rmse != 0.0 and np.isfinite(val):
                r["improvement_percent"] = (base_rmse - val) / base_rmse * 100.0
            else:
                r["improvement_percent"] = np.nan
    return records


def evaluate_time(root: Path, t: datetime,
                  excluded_members: Sequence[str] = ()) -> list[dict]:
    return evaluate_time_variables(root, t, (VARIABLE,), excluded_members)[VARIABLE]


def evaluate_worker(job: tuple[Path, datetime, tuple[str, ...], tuple[str, ...]]
                    ) -> dict[str, list[dict]]:
    root, t, variables, excluded_members = job
    return evaluate_time_variables(root, t, variables, excluded_members)


def exp_color(exp: str) -> str:
    return EXP_COLORS.get(exp, EXP_COLORS.get(f"6mem_{exp}", "#555555"))


def plot_series(df: pd.DataFrame, y_col: str, ylabel: str, out_png: Path, percent: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for exp in EXPERIMENTS:
        for filt in FILTERS:
            sub = df[(df["experiment"] == exp) & (df["filter"] == filt)].sort_values("time_dt")
            ax.plot(sub["time_dt"], sub[y_col], color=exp_color(exp),
                    linestyle=FILTER_LINESTYLES[filt], linewidth=2.1,
                    marker=FILTER_MARKERS[filt], markersize=3.5,
                    label=f"{exp} / {filt}", dash_capstyle="butt")
    if percent:
        ax.axhline(0.0, color="0.35", linewidth=1.0, zorder=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    ax.set_xlabel("Forecast time")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.legend(loc="best", frameon=False, fontsize=9, handlelength=4.0)
    fig.autofmt_xdate()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def axis_labels(variable: str) -> tuple[str, str]:
    if variable == VARIABLE:
        abs_label = f"TC {INNER_RADIUS_KM:g} km mean member RMSE of {variable} (W m-2)"
        rel_label = f"{variable} RMSE improvement vs {BASELINE[0]} / {BASELINE[1]} (%)"
    else:
        unit = VARIABLE_SPECS[variable]["unit"]
        abs_label = f"{variable} {INNER_RADIUS_KM:g} km RMSE ({unit})"
        rel_label = f"{variable} RMSE improvement vs baseline (%)"
    return abs_label, rel_label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("./figs"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--variables", nargs="+", default=[VARIABLE],
                        help="WRF 2D variables to evaluate (default: HFX)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of worker processes for times (default: 1)")
    parser.add_argument("--exclude-member-at", action="append", default=[],
                        metavar="TIME=MEMBER",
                        help="Exclude a member at one time from all experiments and "
                             "baseline (repeatable), e.g. 2018-09-10_08:30:00=033")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    variables = list(dict.fromkeys(args.variables))
    for var in variables:
        if var not in VARIABLE_SPECS:
            parser.error(f"unsupported variable: {var}")
    try:
        exclude_map = parse_exclude_member_at(args.exclude_member_at)
    except ValueError as exc:
        parser.error(str(exc))

    times = build_times("2018-09-10_00:30:00", "2018-09-10_09:00:00", 30)
    jobs = [(args.root, t, tuple(variables), exclude_map.get(t, ())) for t in times]
    results: list[dict[str, list[dict]]] = []
    if args.workers == 1:
        for t, job in zip(times, jobs):
            print(f"Processing {wrf_time_name(t)}", flush=True)
            results.append(evaluate_worker(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, (t, res) in enumerate(zip(times, executor.map(evaluate_worker, jobs)), start=1):
                print(f"Processed {wrf_time_name(t)} ({i}/{len(times)})", flush=True)
                results.append(res)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for var in variables:
        records = []
        for res in results:
            records.extend(res[var])
        df = pd.DataFrame.from_records(records)
        name = var.lower()
        csv_path = args.out_dir / f"{name}_rmse_timeseries.csv"
        df.to_csv(csv_path, index=False)

        plot_df = df.assign(time_dt=pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S"))
        rmse_col = VARIABLE_SPECS[var]["rmse_col"]
        abs_png = args.out_dir / f"{name}_rmse_absolute.png"
        rel_png = args.out_dir / f"{name}_rmse_relative.png"
        abs_label, rel_label = axis_labels(var)
        plot_series(plot_df, rmse_col, abs_label, abs_png)
        plot_series(plot_df, "improvement_percent", rel_label, rel_png, percent=True)
        print(f"Saved {csv_path}")
        print(f"Saved {abs_png}")
        print(f"Saved {rel_png}")


if __name__ == "__main__":
    main()
