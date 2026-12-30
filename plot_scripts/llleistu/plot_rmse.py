#!/usr/bin/env python3
"""Plot 150 km mean-member HFX spatial RMSE vs NR and improvement vs uncoupled EAKF."""
from __future__ import annotations

import argparse
import os
import sys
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


def cycle_dir_for_time(t: datetime) -> str:
    hours = int((t - BASE_TIME).total_seconds() // (3 * 3600))
    start = BASE_TIME + timedelta(hours=3 * hours)
    if t == start and start > BASE_TIME:
        start -= timedelta(hours=3)
    return f"{start.day:02d}_{start.hour:02d}_00"


def member_file(root: Path, exp: str, filt: str, member: str, t: datetime) -> Path:
    return root / exp / filt / "wrfout" / cycle_dir_for_time(t) / member / f"wrfout_d02_{wrf_time_name(t)}"


def nr_file(root: Path, t: datetime) -> Path:
    return root / "NR_wrfout" / "2domain" / f"wrfout_d02_{wrf_time_name(t)}"


def read_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def _load(nc: Dataset, name: str) -> np.ndarray:
        arr = np.ma.asarray(nc.variables[name][0], dtype=float)
        return np.asarray(np.ma.filled(arr, np.nan), dtype=float)

    with Dataset(path) as nc:
        lats = _load(nc, "XLAT")
        lons = _load(nc, "XLONG")
        values = _load(nc, VARIABLE)
    return lats, lons, values


def build_nr_interpolator(path: Path, center_lat: float, center_lon: float) -> LinearNDInterpolator:
    lats, lons, values = read_field(path)
    sel = latlon_distance_km(lats, lons, center_lat, center_lon) <= NR_BUFFER_KM
    pts = np.column_stack((lons[sel], lats[sel]))
    vals = values[sel]
    ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
    if ok.sum() < 3:
        raise ValueError(f"Not enough NR {VARIABLE} points within {NR_BUFFER_KM} km: {path}")
    return LinearNDInterpolator(pts[ok], vals[ok], fill_value=np.nan)


def evaluate_time(root: Path, t: datetime) -> list[dict]:
    nrf = nr_file(root, t)
    clat, clon, cpres = read_nr_tc_center(nrf)
    interp = build_nr_interpolator(nrf, clat, clon)
    grid_cache: dict[tuple, tuple] = {}
    records = []

    for exp in EXPERIMENTS:
        for filt in FILTERS:
            rmses, points = [], []
            for mem in MEMBERS:
                mf = member_file(root, exp, filt, mem, t)
                if not mf.exists():
                    raise FileNotFoundError(mf)
                lats, lons, vals = read_field(mf)
                key = (lats.shape, float(lats[0, 0]), float(lats[-1, -1]),
                       float(lons[0, 0]), float(lons[-1, -1]))
                hit = grid_cache.get(key)
                if hit is not None and np.array_equal(hit[0], lats) and np.array_equal(hit[1], lons):
                    nr_on, grid_mask = hit[2], hit[3]
                else:
                    nr_on = np.asarray(interp(lons, lats), dtype=float)
                    grid_mask = np.isfinite(nr_on) & (
                        latlon_distance_km(lats, lons, clat, clon) <= INNER_RADIUS_KM)
                    grid_cache[key] = (lats, lons, nr_on, grid_mask)
                mask = grid_mask & np.isfinite(vals)
                n = int(mask.sum())
                if n == 0:
                    raise ValueError(
                        f"No valid {VARIABLE} grid points within {INNER_RADIUS_KM:g} km: {mf}")
                points.append(n)
                rmses.append(spatial_rmse(vals, nr_on, mask))

            finite = np.isfinite(rmses)
            mean_rmse = float(np.mean(np.asarray(rmses)[finite])) if finite.any() else np.nan
            records.append({
                "time": wrf_time_name(t),
                "experiment": exp,
                "filter": filt,
                "center_lat": clat,
                "center_lon": clon,
                "center_pressure": cpres,
                "n_members": int(finite.sum()),
                "mean_points": float(np.mean(points)) if points else np.nan,
                "rmse_w_m2": mean_rmse,
            })

    base_rmse = next(r["rmse_w_m2"] for r in records
                     if (r["experiment"], r["filter"]) == BASELINE)
    for r in records:
        val = r["rmse_w_m2"]
        r["baseline_rmse_w_m2"] = base_rmse
        if np.isfinite(base_rmse) and base_rmse != 0.0 and np.isfinite(val):
            r["improvement_percent"] = (base_rmse - val) / base_rmse * 100.0
        else:
            r["improvement_percent"] = np.nan
    return records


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("./figs"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    times = build_times("2018-09-10_00:30:00", "2018-09-10_09:00:00", 30)
    records = []
    for t in times:
        print(f"Processing {wrf_time_name(t)}")
        records.extend(evaluate_time(args.root, t))
    df = pd.DataFrame.from_records(records)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "hfx_rmse_timeseries.csv"
    df.to_csv(csv_path, index=False)

    plot_df = df.assign(time_dt=pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S"))
    abs_png = args.out_dir / "hfx_rmse_absolute.png"
    rel_png = args.out_dir / "hfx_rmse_relative.png"
    plot_series(plot_df, "rmse_w_m2",
                f"TC {INNER_RADIUS_KM:g} km mean member RMSE of {VARIABLE} (W m-2)", abs_png)
    plot_series(plot_df, "improvement_percent",
                f"{VARIABLE} RMSE improvement vs {BASELINE[0]} / {BASELINE[1]} (%)", rel_png, percent=True)
    print(f"Saved {csv_path}")
    print(f"Saved {abs_png}")
    print(f"Saved {rel_png}")


if __name__ == "__main__":
    main()
