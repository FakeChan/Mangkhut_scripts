#!/usr/bin/env python3
"""Compare TC intensity (min SLP, max 10 m wind) of 50-member priors against NR."""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rmse import (
    EXPERIMENTS,
    FILTERS,
    MEMBERS,
    ROOT,
    build_times,
    cycle_dir_for_time,
    exp_color,
    member_file,
    nr_file,
    parse_exclude_member_at,
)
from plot_cycle_rmse_times import FILTER_LINESTYLES, FILTER_MARKERS, wrf_time_name

START_TIME = "2018-09-10_00:30:00"
END_TIME = "2018-09-10_09:00:00"
INTERVAL_MIN = 30
PSFC_OFFSET_PA = 500.0
BBOX_PAD = 10
VERTICAL_VARS = ("T", "P", "PB", "PH", "PHB", "QVAPOR")
COLUMNS = [
    "time", "experiment", "filter", "source_cycle", "n_members", "excluded_members",
    "nr_min_slp_hpa", "prior_mean_min_slp_hpa",
    "min_slp_signed_bias_hpa", "min_slp_abs_bias_hpa",
    "nr_max_wind_ms", "prior_mean_max_wind_ms",
    "max_wind_signed_bias_ms", "max_wind_abs_bias_ms",
]


def _require_var(nc, name: str, path: Path):
    if name not in nc.variables:
        raise KeyError(f"missing variable {name} in {path}")
    return nc.variables[name]


def _valid_array(nc, name: str, path: Path, slc=None) -> np.ndarray:
    """Read time 0 (cropped on read when slc is given), reject masked/fill/non-finite values."""
    var = _require_var(nc, name, path)
    raw = var[(0,) + tuple(slc)] if slc is not None else var[0]
    arr = np.ma.asarray(raw)
    mask = np.ma.getmaskarray(arr)
    data = np.ma.getdata(arr)
    if mask.any() or not np.isfinite(data).all():
        bad = int(mask.sum()) + int((~np.isfinite(data) & ~mask).sum())
        raise ValueError(f"invalid/masked {name} values ({bad}) in {path}")
    return data


def _slp_from_cache(nc, cache: dict, path: Path) -> np.ndarray:
    import wrf  # local import: wrf-python is only available on the server

    try:
        slp = wrf.getvar(nc, "slp", units="hPa", meta=False, cache=cache)
    except Exception as exc:
        raise RuntimeError(f"wrf.getvar('slp') failed for {path}: {exc}") from exc
    arr = np.ma.asarray(slp)
    if np.ma.getmaskarray(arr).any() or not np.isfinite(np.ma.getdata(arr)).all():
        raise ValueError(f"invalid/masked SLP from wrf.getvar in {path}")
    data = np.ma.getdata(arr)
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"unexpected SLP shape {data.shape} in {path}")
    return data


def _slp_field(nc, path: Path, full_slp: bool) -> float:
    """Min SLP (hPa) via wrf.getvar; use PSFC only to locate an ocean-core crop."""
    psfc = _valid_array(nc, "PSFC", path)
    ny, nx = psfc.shape

    if not full_slp:
        core = psfc <= float(np.min(psfc)) + PSFC_OFFSET_PA
        rows = np.flatnonzero(core.any(axis=1))
        cols = np.flatnonzero(core.any(axis=0))
        j0 = max(0, int(rows[0]) - BBOX_PAD)
        j1 = min(ny, int(rows[-1]) + 1 + BBOX_PAD)
        i0 = max(0, int(cols[0]) - BBOX_PAD)
        i1 = min(nx, int(cols[-1]) + 1 + BBOX_PAD)
        if (j0, j1, i0, i1) != (0, ny, 0, nx):
            slc = (slice(None), slice(j0, j1), slice(i0, i1))
            cache = {v: _valid_array(nc, v, path, slc) for v in VERTICAL_VARS}
            cache["PSFC"] = psfc[j0:j1, i0:i1]
            try:
                slp = _slp_from_cache(nc, cache, path)
            except Exception:
                slp = None
            if slp is not None and slp.shape == (j1 - j0, i1 - i0):
                jj, ii = np.unravel_index(int(np.argmin(slp)), slp.shape)
                if 0 < jj < slp.shape[0] - 1 and 0 < ii < slp.shape[1] - 1:
                    return float(slp[jj, ii])
            # Crop-edge minimum (or cropped call failed): safely fall back to full domain.

    cache = {v: _valid_array(nc, v, path) for v in VERTICAL_VARS}
    cache["PSFC"] = psfc
    return float(np.min(_slp_from_cache(nc, cache, path)))


def compute_intensities(path: Path, full_slp: bool = False) -> tuple[float, float]:
    """Return (min SLP hPa, max 10 m wind m/s) reading the file once."""
    if not path.exists():
        raise FileNotFoundError(f"missing input file: {path}")
    try:
        nc = Dataset(path)
    except Exception as exc:
        raise OSError(f"failed to open {path}: {exc}") from exc
    with nc:
        u10 = _valid_array(nc, "U10", path).astype(np.float64)
        v10 = _valid_array(nc, "V10", path).astype(np.float64)
        max_wind = float(np.max(np.hypot(u10, v10)))
        min_slp = _slp_field(nc, path, full_slp)
    return min_slp, max_wind


def evaluate_time(root: Path, t: datetime, excluded_members: tuple[str, ...],
                  full_slp: bool) -> list[dict]:
    excluded = set(excluded_members)
    if excluded - set(MEMBERS):
        raise ValueError(
            f"unknown excluded members at {wrf_time_name(t)}: {sorted(excluded - set(MEMBERS))}")
    if excluded >= set(MEMBERS):
        raise ValueError(f"no members left at {wrf_time_name(t)} after exclusions")

    nr_n = nr_file(root, t)
    nr_slp, nr_wind = compute_intensities(nr_n, full_slp)
    source_cycle = cycle_dir_for_time(t)
    excluded_str = ";".join(sorted(excluded))
    rows: list[dict] = []
    for exp in EXPERIMENTS:
        for filt in FILTERS:
            slps: list[float] = []
            winds: list[float] = []
            for mem in MEMBERS:
                if mem in excluded:
                    continue
                slp_m, wind_m = compute_intensities(
                    member_file(root, exp, filt, mem, t), full_slp)
                slps.append(slp_m)
                winds.append(wind_m)
            mean_slp = float(np.mean(slps))
            mean_wind = float(np.mean(winds))
            rows.append({
                "time": wrf_time_name(t),
                "experiment": exp,
                "filter": filt,
                "source_cycle": source_cycle,
                "n_members": len(slps),
                "excluded_members": excluded_str,
                "nr_min_slp_hpa": nr_slp,
                "prior_mean_min_slp_hpa": mean_slp,
                "min_slp_signed_bias_hpa": mean_slp - nr_slp,
                "min_slp_abs_bias_hpa": abs(mean_slp - nr_slp),
                "nr_max_wind_ms": nr_wind,
                "prior_mean_max_wind_ms": mean_wind,
                "max_wind_signed_bias_ms": mean_wind - nr_wind,
                "max_wind_abs_bias_ms": abs(mean_wind - nr_wind),
            })
    return rows


def evaluate_worker(job: tuple[Path, datetime, tuple[str, ...], bool]
                    ) -> tuple[str, list[dict]]:
    root, t, excluded_members, full_slp = job
    name = wrf_time_name(t)
    print(f"Processing {name}", flush=True)
    return name, evaluate_time(root, t, excluded_members, full_slp)


def save_rows(path: Path, rows: list[dict]) -> None:
    pd.DataFrame.from_records(rows, columns=COLUMNS).to_csv(path, index=False)


def plot_bias(df: pd.DataFrame, out_png: Path, abs_bias: bool) -> None:
    tag = "abs_bias" if abs_bias else "signed_bias"
    panels = [
        (f"min_slp_{tag}_hpa",
         "|Min SLP bias| (hPa)" if abs_bias else "Min SLP bias (hPa)",
         "Min SLP: |ensemble mean − NR|" if abs_bias else "Min SLP: ensemble mean − NR"),
        (f"max_wind_{tag}_ms",
         "|Max 10 m wind bias| (m s⁻¹)" if abs_bias else "Max 10 m wind bias (m s⁻¹)",
         "Max 10 m wind: |ensemble mean − NR|" if abs_bias
         else "Max 10 m wind: ensemble mean − NR"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.0), sharex=True)
    handles = []
    for ax, (col, ylabel, title) in zip(axes, panels):
        for exp in EXPERIMENTS:
            for filt in FILTERS:
                sub = df[(df["experiment"] == exp) &
                         (df["filter"] == filt)].sort_values("time_dt")
                line, = ax.plot(
                    sub["time_dt"], sub[col], color=exp_color(exp),
                    linestyle=FILTER_LINESTYLES[filt], linewidth=2.0,
                    marker=FILTER_MARKERS[filt], markersize=4.0,
                    label=f"{exp} / {filt}", dash_capstyle="butt")
                if ax is axes[0]:
                    handles.append(line)
        ax.axhline(0.0, color="0.35", linewidth=1.0, linestyle="--", zorder=0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
        ax.tick_params(axis="x", labelrotation=45)
    axes[1].xaxis.set_major_locator(mdates.MinuteLocator(byminute=(0, 30)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].set_xlabel("Time (UTC), 2018-09-10")
    fig.legend(handles, [h.get_label() for h in handles], loc="center left",
               bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9,
               title="Experiment / Filter")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("./figs"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of worker processes for times (default: 1)")
    parser.add_argument("--exclude-member-at", action="append", default=[],
                        metavar="TIME=MEMBER",
                        help="Exclude a member at one time from all experiments "
                             "(repeatable), e.g. 2018-09-10_08:30:00=033")
    parser.add_argument("--full-slp", action="store_true",
                        help="Compute SLP on the full d02 domain instead of PSFC core crop")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    try:
        exclude_map = parse_exclude_member_at(args.exclude_member_at)
    except ValueError as exc:
        parser.error(str(exc))

    times = build_times(START_TIME, END_TIME, INTERVAL_MIN)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.root, t, exclude_map.get(t, ()), args.full_slp) for t in times]
    results: list[tuple[str, list[dict]]] = []
    if args.workers == 1:
        for i, job in enumerate(jobs, 1):
            result = evaluate_worker(job)
            results.append(result)
            save_rows(args.out_dir / f"intensity_{result[0].replace(':', '')}.csv", result[1])
            print(f"Processed {result[0]} ({i}/{len(times)})", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, result in enumerate(executor.map(evaluate_worker, jobs), 1):
                results.append(result)
                save_rows(args.out_dir / f"intensity_{result[0].replace(':', '')}.csv",
                          result[1])
                print(f"Processed {result[0]} ({i}/{len(times)})", flush=True)

    rows = [row for _, time_rows in results for row in time_rows]
    df = pd.DataFrame.from_records(rows, columns=COLUMNS).sort_values(
        ["time", "experiment", "filter"], kind="stable")
    csv_path = args.out_dir / "intensity_timeseries.csv"
    df.to_csv(csv_path, index=False)
    plot_df = df.assign(time_dt=pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S"))
    bias_png = args.out_dir / "intensity_bias.png"
    abs_png = args.out_dir / "intensity_abs_bias.png"
    plot_bias(plot_df, bias_png, abs_bias=False)
    plot_bias(plot_df, abs_png, abs_bias=True)
    print(f"Saved {csv_path}")
    print(f"Saved {bias_png}")
    print(f"Saved {abs_png}")


if __name__ == "__main__":
    main()
