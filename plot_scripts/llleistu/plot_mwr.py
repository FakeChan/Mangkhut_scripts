#!/usr/bin/env python3
"""Four MWR-style summary figures for coupled ocean-atmosphere DA of T2 and TSK."""
from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

# Constants and styles mirrored from plot_cycle_rmse_times.py / plot_rmse.py.
EXP_COLORS = {
    "6mem_oceanAssim0Run0": "#0072B2",  # blue
    "6mem_oceanAssim0Run1": "#D55E00",  # vermillion
    "6mem_oceanAssim1Run1": "#009E73",  # bluish green
}
FILTER_LINESTYLES = {
    "EAKF": "-",
    "QCF_RHF": (0, (5, 2)),
}
FILTER_MARKERS = {
    "EAKF": "o",
    "QCF_RHF": "s",
}

BASE_TIME = datetime(2018, 9, 10, 0, 0)
START_TIME = "2018-09-10_00:30:00"
END_TIME = "2018-09-10_09:00:00"
STEP_MINUTES = 30
TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"
N_TIMES = 18
PRIOR_HOURS = (3.0, 6.0, 9.0)
GUIDE_HOURS = (3.0, 6.0)
TIME_TICKS = (1.0, 3.0, 5.0, 7.0, 9.0)
UTC_DATE_LABEL = "10 September 2018"

VARIABLES = ("T2", "TSK")
CSV_NAMES = {"T2": "t2_rmse_timeseries.csv", "TSK": "tsk_rmse_timeseries.csv"}
METRIC_COLUMNS = ("ensemble_mean_rmse_k", "rms_spread_k", "crps_k")
METRIC_AXIS_LABELS = ("Ensemble-mean RMSE (K)", "RMS sample spread (K)", "CRPS (K)")
METRIC_TITLES = ("Ensemble-mean RMSE", "RMS sample spread", "CRPS")

COUPLINGS = (
    {"short": "NC", "experiment": "oceanAssim0Run0"},
    {"short": "WC", "experiment": "oceanAssim0Run1"},
    {"short": "SC", "experiment": "oceanAssim1Run1"},
)
FILTERS = ("EAKF", "QCF_RHF")
GROUP_SPECS = tuple(
    {
        "name": f"{c['short']}-{f}",
        "coupling": c["short"],
        "experiment": c["experiment"],
        "filter": f,
    }
    for c in COUPLINGS
    for f in FILTERS
)
GROUP_COLORS = tuple(EXP_COLORS["6mem_" + g["experiment"]] for g in GROUP_SPECS)
GROUP_LINESTYLES = tuple(FILTER_LINESTYLES[g["filter"]] for g in GROUP_SPECS)
GROUP_MARKERS = tuple(FILTER_MARKERS[g["filter"]] for g in GROUP_SPECS)

CONTRASTS = (
    {
        "key": "filter_gain",
        "column_title": "Filter gain (3-coupling mean)\nEAKF − QCF_RHF",
        "line_title": "QCF_RHF vs EAKF\n(within coupling)",
        "pairs": ((0, 1), (2, 3), (4, 5)),
        "line_labels": ("NC", "WC", "SC"),
    },
    {
        "key": "wc_gain",
        "column_title": "WC gain (2-filter mean)\nNC − WC",
        "line_title": "WC vs NC\n(within filter)",
        "pairs": ((0, 2), (1, 3)),
        "line_labels": ("EAKF", "QCF_RHF"),
    },
    {
        "key": "sc_gain",
        "column_title": "SC gain (2-filter mean)\nWC − SC",
        "line_title": "SC vs WC\n(within filter)",
        "pairs": ((2, 4), (3, 5)),
        "line_labels": ("EAKF", "QCF_RHF"),
    },
)

CACHE_KEYS = ("time", "metrics", "radial", "maps", "member_rmse")
CACHE_SHAPES = {
    "metrics": (2, 6, 3),
    "radial": (2, 6, 15),
    "maps": (2, 6, 101, 101),
    "member_rmse": (2, 6),
}
CROSSCHECK_RTOL = 1e-4
CROSSCHECK_ATOL = 1e-5

RADIAL_EDGES_KM = np.arange(0.0, 150.0 + 1e-6, 10.0)
RADIAL_MIN_KM = RADIAL_EDGES_KM[:-1]
RADIAL_MAX_KM = RADIAL_EDGES_KM[1:]
TIME_EDGES_HOUR = np.arange(0.25, 9.25 + 1e-6, 0.5)
MIN_VALID_TIMES = 16
COLOR_PERCENTILE = 98.0

MAP_CENTERS_KM = np.arange(-150.0, 150.0 + 0.01, 3.0)
MAP_EDGES_KM = np.arange(-151.5, 151.5 + 0.01, 3.0)
MAP_TICKS_KM = (-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0)
MAP_RINGS_KM = (50.0, 100.0, 150.0)
DIVERGING_CMAP = plt.get_cmap("RdBu").copy()
DIVERGING_CMAP.set_bad("#E6E6E6")


def build_expected_times() -> list[datetime]:
    t = datetime.strptime(START_TIME, TIME_FORMAT)
    end = datetime.strptime(END_TIME, TIME_FORMAT)
    times = []
    while t <= end:
        times.append(t)
        t += timedelta(minutes=STEP_MINUTES)
    if len(times) != N_TIMES:
        raise RuntimeError(f"expected {N_TIMES} times, built {len(times)}")
    return times


EXPECTED_TIMES = tuple(build_expected_times())
EXPECTED_TIME_STRS = tuple(t.strftime(TIME_FORMAT) for t in EXPECTED_TIMES)
TIME_HOURS = np.array(
    [(t - BASE_TIME).total_seconds() / 3600.0 for t in EXPECTED_TIMES], dtype=float
)


def cache_filename(t: datetime) -> str:
    return f"{t.strftime('%H%M')}.npz"


def is_prior_hour(hour: float) -> bool:
    return any(abs(hour - h) < 1e-9 for h in PRIOR_HOURS)


def _time_scalar_string(raw: np.ndarray, path: Path) -> str:
    arr = np.asarray(raw)
    if arr.size != 1:
        raise ValueError(f"{path}: time must be a string scalar, got shape {arr.shape}")
    value = arr.reshape(-1)[0]
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    return str(value)


def load_rmse_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing CSV file: {path}")
    df = pd.read_csv(path, dtype={"time": str, "experiment": str, "filter": str})
    required = ["time", "experiment", "filter", "rmse_k"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    df = df.copy()
    for col in ("time", "experiment", "filter"):
        df[col] = df[col].astype(str)
    df["rmse_k"] = pd.to_numeric(df["rmse_k"], errors="coerce")
    if not np.isfinite(df["rmse_k"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite rmse_k values")

    times = set(df["time"])
    expected_times = set(EXPECTED_TIME_STRS)
    if times != expected_times:
        missing_t = sorted(expected_times - times)
        extra_t = sorted(times - expected_times)
        raise ValueError(
            f"{path}: times do not match expected 18 UTC times "
            f"(missing={missing_t}, unexpected={extra_t})"
        )

    expected_groups = {(g["experiment"], g["filter"]) for g in GROUP_SPECS}
    groups = set(zip(df["experiment"], df["filter"]))
    if groups != expected_groups:
        raise ValueError(
            f"{path}: experiment/filter groups {sorted(groups)} != expected "
            f"{sorted(expected_groups)}"
        )
    if len(df) != N_TIMES * len(GROUP_SPECS):
        raise ValueError(
            f"{path}: expected {N_TIMES * len(GROUP_SPECS)} rows, got {len(df)}"
        )
    if df.duplicated(subset=["time", "experiment", "filter"]).any():
        raise ValueError(f"{path}: duplicate time/experiment/filter rows")
    return df


def load_cache_file(path: Path, expected_time: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"missing cache NPZ: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            files = set(npz.files)
            missing = [key for key in CACHE_KEYS if key not in files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            data = {key: np.asarray(npz[key]) for key in CACHE_KEYS}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{path}: failed to read NPZ: {exc}") from exc

    actual_time = _time_scalar_string(data["time"], path)
    if actual_time != expected_time:
        raise ValueError(f"{path}: time {actual_time!r} != expected {expected_time!r}")
    for key, shape in CACHE_SHAPES.items():
        if data[key].shape != shape:
            raise ValueError(
                f"{path}: {key} shape {data[key].shape} != expected {shape}"
            )
        data[key] = np.asarray(data[key], dtype=float)

    for key in ("metrics", "radial", "member_rmse"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{path}: non-finite values in {key}")
    return data


def cross_check_cache(
    cache: dict[str, dict[str, np.ndarray]],
    csv_lookup: dict[str, dict[tuple[str, str, str], float]],
) -> None:
    for var_idx, var in enumerate(VARIABLES):
        lookup = csv_lookup[var]
        for time_str in EXPECTED_TIME_STRS:
            member_rmse = cache[time_str]["member_rmse"][var_idx]
            for group_idx, group in enumerate(GROUP_SPECS):
                key = (time_str, group["experiment"], group["filter"])
                if key not in lookup:
                    raise ValueError(f"missing CSV row for {var} {key}")
                cache_val = float(member_rmse[group_idx])
                csv_val = float(lookup[key])
                if not np.isclose(cache_val, csv_val, rtol=CROSSCHECK_RTOL,
                                  atol=CROSSCHECK_ATOL):
                    raise ValueError(
                        f"member_rmse mismatch for {var} {time_str} {group['name']}: "
                        f"cache={cache_val:.8g}, csv={csv_val:.8g}"
                    )


def load_inputs(csv_dir: Path, cache_dir: Path):
    csv_lookup: dict[str, dict[tuple[str, str, str], float]] = {}
    for var in VARIABLES:
        df = load_rmse_csv(csv_dir / CSV_NAMES[var])
        csv_lookup[var] = {
            (row.time, row.experiment, row.filter): float(row.rmse_k)
            for row in df.itertuples(index=False)
        }
    cache = {
        time_str: load_cache_file(cache_dir / cache_filename(t), time_str)
        for t, time_str in zip(EXPECTED_TIMES, EXPECTED_TIME_STRS)
    }
    cross_check_cache(cache, csv_lookup)
    return csv_lookup, cache


def compute_fig1_table(csv_lookup) -> pd.DataFrame:
    rows = []
    for var in VARIABLES:
        lookup = csv_lookup[var]
        for time_str, hour in zip(EXPECTED_TIME_STRS, TIME_HOURS):
            prior = bool(is_prior_hour(hour))
            for col_idx, contrast in enumerate(CONTRASTS, start=1):
                for pair_idx, (control_idx, target_idx) in enumerate(contrast["pairs"]):
                    cg = GROUP_SPECS[control_idx]
                    tg = GROUP_SPECS[target_idx]
                    control = lookup[(time_str, cg["experiment"], cg["filter"])]
                    target = lookup[(time_str, tg["experiment"], tg["filter"])]
                    reduction = (
                        100.0 * (control - target) / control
                        if np.isfinite(control) and control != 0.0
                        else np.nan
                    )
                    rows.append({
                        "time": time_str,
                        "hour_utc": float(hour),
                        "variable": var,
                        "column": col_idx,
                        "contrast": contrast["key"],
                        "series": contrast["line_labels"][pair_idx],
                        "control_group": cg["name"],
                        "target_group": tg["name"],
                        "control_rmse_k": float(control),
                        "target_rmse_k": float(target),
                        "reduction_percent": reduction,
                        "is_prior": prior,
                    })
    return pd.DataFrame.from_records(rows)


def paired_reduction(values: np.ndarray, pairs) -> np.ndarray:
    """mean(control - target) over pairs; values has group axis first."""
    diffs = np.stack([values[control] - values[target] for control, target in pairs],
                     axis=0)
    return np.mean(diffs, axis=0)


def compute_fig2(cache):
    n_bins = len(RADIAL_EDGES_KM) - 1
    values = np.empty(
        (len(VARIABLES), len(CONTRASTS), len(EXPECTED_TIMES), n_bins), dtype=float
    )
    rows = []
    for var_idx, var in enumerate(VARIABLES):
        for t_idx, (time_str, hour) in enumerate(zip(EXPECTED_TIME_STRS, TIME_HOURS)):
            radial = cache[time_str]["radial"][var_idx]
            for c_idx, contrast in enumerate(CONTRASTS):
                reduction = paired_reduction(radial, contrast["pairs"])
                values[var_idx, c_idx, t_idx] = reduction
                for bin_idx, value in enumerate(reduction):
                    rows.append({
                        "time": time_str,
                        "hour_utc": float(hour),
                        "variable": var,
                        "column": c_idx + 1,
                        "contrast": contrast["key"],
                        "radius_min_km": float(RADIAL_MIN_KM[bin_idx]),
                        "radius_max_km": float(RADIAL_MAX_KM[bin_idx]),
                        "reduction_k": float(value),
                        "is_prior": bool(is_prior_hour(hour)),
                    })
    return values, pd.DataFrame.from_records(rows)


def compute_fig3_table(cache) -> pd.DataFrame:
    rows = []
    for var_idx, var in enumerate(VARIABLES):
        for time_str, hour in zip(EXPECTED_TIME_STRS, TIME_HOURS):
            metrics = cache[time_str]["metrics"][var_idx]
            for g_idx, group in enumerate(GROUP_SPECS):
                rows.append({
                    "time": time_str,
                    "hour_utc": float(hour),
                    "variable": var,
                    "group": group["name"],
                    "coupling": group["coupling"],
                    "experiment": group["experiment"],
                    "filter": group["filter"],
                    "ensemble_mean_rmse_k": float(metrics[g_idx, 0]),
                    "rms_spread_k": float(metrics[g_idx, 1]),
                    "crps_k": float(metrics[g_idx, 2]),
                    "is_prior": bool(is_prior_hour(hour)),
                })
    return pd.DataFrame.from_records(rows)


def map_reduction_at_time(maps_by_group: np.ndarray, pairs) -> np.ndarray:
    """Paired MSE reduction at one time, valid only where every pair is valid."""
    diffs = np.stack([maps_by_group[control] - maps_by_group[target]
                      for control, target in pairs], axis=0)
    valid = np.all(np.isfinite(diffs), axis=0)
    out = np.full(diffs.shape[1:], np.nan, dtype=float)
    if valid.any():
        out[valid] = diffs[:, valid].mean(axis=0)
    return out


def composite_map_reduction(maps_by_time: np.ndarray, pairs,
                            min_valid: int = MIN_VALID_TIMES):
    """Equal-time composite of paired MSE reduction over valid times."""
    if maps_by_time.shape[0] != N_TIMES:
        raise ValueError(
            f"expected {N_TIMES} times for map composite, got {maps_by_time.shape[0]}"
        )
    ny, nx = maps_by_time.shape[2:]
    total = np.zeros((ny, nx), dtype=float)
    counts = np.zeros((ny, nx), dtype=np.int16)
    for t_idx in range(maps_by_time.shape[0]):
        reduction = map_reduction_at_time(maps_by_time[t_idx], pairs)
        valid = np.isfinite(reduction)
        total[valid] += reduction[valid]
        counts[valid] += 1
    composite = np.full((ny, nx), np.nan, dtype=float)
    keep = counts >= min_valid
    composite[keep] = total[keep] / counts[keep]
    return composite, counts


def compute_fig4(cache):
    ny, nx = len(MAP_CENTERS_KM), len(MAP_CENTERS_KM)
    reduction = np.full(
        (len(VARIABLES), len(CONTRASTS), ny, nx), np.nan, dtype=float
    )
    counts = np.zeros(
        (len(VARIABLES), len(CONTRASTS), ny, nx), dtype=np.int16
    )
    for var_idx, var in enumerate(VARIABLES):
        maps_by_time = np.stack(
            [cache[time_str]["maps"][var_idx] for time_str in EXPECTED_TIME_STRS],
            axis=0,
        )
        for c_idx, contrast in enumerate(CONTRASTS):
            comp, count = composite_map_reduction(maps_by_time, contrast["pairs"])
            reduction[var_idx, c_idx] = comp
            counts[var_idx, c_idx] = count
    return reduction, counts


def symmetric_color_limit(values: np.ndarray, percentile: float = COLOR_PERCENTILE) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    limit = float(np.percentile(np.abs(finite), percentile))
    if not np.isfinite(limit) or limit <= 0.0:
        return 1.0
    return limit


def format_colorbar_tick(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    return f"{value:.2g}"


def add_panel_colorbar(fig, ax, mappable, label: str, limit: float,
                       gap_in: float, height_in: float):
    pos = ax.get_position()
    fig_h = fig.get_figheight()
    gap = gap_in / fig_h
    height = height_in / fig_h
    cax = fig.add_axes([pos.x0, pos.y0 - gap - height, pos.width, height])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both")
    ticks = [float(v) for v in MaxNLocator(nbins=4, symmetric=True).tick_values(-limit, limit)
             if -limit <= v <= limit]
    if not ticks:
        ticks = [-limit, 0.0, limit]
    cbar.set_ticks(ticks)
    cbar.ax.set_xticklabels([format_colorbar_tick(v) for v in ticks], fontsize=7.0)
    cbar.ax.tick_params(length=2.0, width=0.5, pad=1.0, labelsize=7.0)
    cbar.set_label(label, fontsize=8.0, labelpad=1.5)
    cbar.outline.set_linewidth(0.5)
    return cbar


def style_curve_axes(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, color="0.86", linestyle="-", linewidth=0.55, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("0.35")
        spine.set_linewidth(0.65)
    ax.tick_params(labelsize=8.4, width=0.6, length=2.5)


def style_time_axis(ax, *, show_xticklabels: bool, show_xlabel: bool = False,
                    prior_inside: bool = False, line_zorder: int = 1) -> None:
    ax.set_xlim(0.2, 9.3)
    ax.set_xticks(list(TIME_TICKS))
    ax.set_xticklabels([f"{int(h):02d}" for h in TIME_TICKS])
    if not show_xticklabels:
        ax.tick_params(axis="x", labelbottom=False)
    for hour in GUIDE_HOURS:
        ax.axvline(hour, color="0.45", linewidth=0.65, linestyle="--",
                   zorder=line_zorder, alpha=0.8)
    if show_xlabel:
        ax.set_xlabel(f"Hour (UTC), {UTC_DATE_LABEL}", labelpad=18, fontsize=10.0)
        for hour in PRIOR_HOURS:
            ax.annotate(
                "prior", xy=(hour, 0.0), xycoords=("data", "axes fraction"),
                xytext=(0, -19), textcoords="offset points",
                ha="center", va="top", fontsize=6.9, color="0.35",
            )
    if prior_inside:
        for hour in PRIOR_HOURS:
            ax.annotate(
                "prior", xy=(hour, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, -2.5), textcoords="offset points",
                ha="center", va="top", fontsize=6.8, color="0.12",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.62, pad=0.5),
                zorder=8,
            )


def add_panel_label(ax, letter: str) -> None:
    ax.text(-0.01, 1.015, f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=11.2, fontweight="bold")


def add_row_labels(fig, axes, labels, x: float = 0.018, fontsize: float = 12.5) -> None:
    for row_idx, label in enumerate(labels):
        pos = axes[row_idx][0].get_position()
        fig.text(x, 0.5 * (pos.y0 + pos.y1), label, rotation=90,
                 ha="center", va="center", fontsize=fontsize, fontweight="bold")


def save_figure(fig, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def plot_fig1(df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.9), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.155,
                        wspace=0.34, hspace=0.42)
    letters = iter("abcdef")
    for row_idx, var in enumerate(VARIABLES):
        for col_idx, contrast in enumerate(CONTRASTS):
            ax = axes[row_idx][col_idx]
            style_curve_axes(ax)
            sub = df[(df["variable"] == var) & (df["contrast"] == contrast["key"])]
            for pair_idx, (_, target_idx) in enumerate(contrast["pairs"]):
                label = contrast["line_labels"][pair_idx]
                series = sub[sub["series"] == label].sort_values("hour_utc")
                ax.plot(
                    series["hour_utc"], series["reduction_percent"],
                    color=GROUP_COLORS[target_idx],
                    linestyle=GROUP_LINESTYLES[target_idx],
                    marker=GROUP_MARKERS[target_idx], markersize=3.0,
                    linewidth=1.8, label=label, dash_capstyle="butt", zorder=3,
                )
            ax.axhline(0.0, color="0.45", linewidth=0.8, zorder=2)
            style_time_axis(
                ax, show_xticklabels=(row_idx == 1),
                show_xlabel=(row_idx == 1), line_zorder=1,
            )
            ax.set_ylabel("RMSE reduction (%)\n(positive = target better)",
                          fontsize=9.6, labelpad=5)
            if row_idx == 0:
                ax.set_title(contrast["line_title"], fontsize=9.9, pad=5)
            ax.legend(loc="best", frameon=False, fontsize=8.0,
                      handlelength=2.4, labelspacing=0.3, borderaxespad=0.4)
            add_panel_label(ax, next(letters))
    add_row_labels(fig, axes, VARIABLES, x=0.022)
    return save_figure(fig, out_dir, "fig1_contributions")


def plot_fig2(values: np.ndarray, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.4), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.87, bottom=0.175,
                        wspace=0.34, hspace=0.58)
    letters = iter("abcdef")
    x_edges = TIME_EDGES_HOUR
    y_edges = RADIAL_EDGES_KM
    grid_x, grid_y = np.meshgrid(x_edges, y_edges)
    for row_idx, var in enumerate(VARIABLES):
        for col_idx, contrast in enumerate(CONTRASTS):
            ax = axes[row_idx][col_idx]
            style_curve_axes(ax)
            panel = values[row_idx, col_idx]  # (18 times, 15 rings)
            limit = symmetric_color_limit(panel)
            im = ax.pcolormesh(
                grid_x, grid_y, panel.T, cmap=DIVERGING_CMAP,
                vmin=-limit, vmax=limit, rasterized=True, zorder=2,
            )
            style_time_axis(
                ax, show_xticklabels=(row_idx == 1), show_xlabel=False,
                prior_inside=True, line_zorder=5,
            )
            ax.set_ylim(0.0, 150.0)
            ax.set_yticks([0.0, 50.0, 100.0, 150.0])
            ax.set_ylabel("Radius from storm center (km)", fontsize=9.5, labelpad=5)
            if row_idx == 0:
                ax.set_title(contrast["column_title"], fontsize=9.9, pad=5)
            add_panel_label(ax, next(letters))
            # colorbar is attached after the main layout is fixed
            ax._mwr_cbar = (im, "RMSE reduction (K)", limit)
    fig.canvas.draw()
    for row_idx in range(2):
        for col_idx in range(3):
            ax = axes[row_idx][col_idx]
            im, label, limit = ax._mwr_cbar
            add_panel_colorbar(fig, ax, im, label, limit, gap_in=0.24, height_in=0.08)
            del ax._mwr_cbar
    fig.text(0.552, 0.024, f"Hour (UTC), {UTC_DATE_LABEL}",
             ha="center", va="bottom", fontsize=10.0)
    add_row_labels(fig, axes, VARIABLES, x=0.022)
    return save_figure(fig, out_dir, "fig2_radius_time")


def plot_fig3(df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 7.2), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.84, bottom=0.15,
                        wspace=0.38, hspace=0.42)
    letters = iter("abcdef")
    handles = []
    labels = []
    for row_idx, var in enumerate(VARIABLES):
        for col_idx, metric_col in enumerate(METRIC_COLUMNS):
            ax = axes[row_idx][col_idx]
            style_curve_axes(ax)
            sub = df[df["variable"] == var]
            for g_idx, group in enumerate(GROUP_SPECS):
                series = sub[sub["group"] == group["name"]].sort_values("hour_utc")
                line, = ax.plot(
                    series["hour_utc"], series[metric_col],
                    color=GROUP_COLORS[g_idx],
                    linestyle=GROUP_LINESTYLES[g_idx],
                    marker=GROUP_MARKERS[g_idx], markersize=3.0,
                    linewidth=1.8, label=group["name"],
                    dash_capstyle="butt", zorder=3,
                )
                if row_idx == 0 and col_idx == 0:
                    handles.append(line)
                    labels.append(group["name"])
            style_time_axis(
                ax, show_xticklabels=(row_idx == 1),
                show_xlabel=(row_idx == 1), line_zorder=1,
            )
            ax.set_ylabel(METRIC_AXIS_LABELS[col_idx], fontsize=9.5, labelpad=5)
            if row_idx == 0:
                ax.set_title(METRIC_TITLES[col_idx], fontsize=10.0, pad=6)
            add_panel_label(ax, next(letters))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.552, 0.985),
               ncol=6, frameon=False, fontsize=8.4, handlelength=2.8,
               handletextpad=0.5, columnspacing=1.3)
    add_row_labels(fig, axes, VARIABLES, x=0.022)
    return save_figure(fig, out_dir, "fig3_ensemble")


def plot_fig4(reduction: np.ndarray, out_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.7), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.90, bottom=0.155,
                        wspace=0.34, hspace=0.40)
    letters = iter("abcdef")
    grid_x, grid_y = np.meshgrid(MAP_EDGES_KM, MAP_EDGES_KM)
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    for row_idx, var in enumerate(VARIABLES):
        for col_idx, contrast in enumerate(CONTRASTS):
            ax = axes[row_idx][col_idx]
            style_curve_axes(ax)
            panel = reduction[row_idx, col_idx]
            limit = symmetric_color_limit(panel)
            im = ax.pcolormesh(
                grid_x, grid_y, panel, cmap=DIVERGING_CMAP,
                vmin=-limit, vmax=limit, rasterized=True, zorder=2,
            )
            for radius in MAP_RINGS_KM:
                ax.plot(radius * np.cos(theta), radius * np.sin(theta),
                        color="0.25", linewidth=0.55, alpha=0.75, zorder=4)
            ax.plot([0.0], [0.0], marker="+", markersize=4.5,
                    color="0.12", markeredgewidth=0.8, linestyle="none", zorder=5)
            ax.set_xlim(MAP_EDGES_KM[0], MAP_EDGES_KM[-1])
            ax.set_ylim(MAP_EDGES_KM[0], MAP_EDGES_KM[-1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(list(MAP_TICKS_KM))
            ax.set_yticks(list(MAP_TICKS_KM))
            ax.tick_params(labelsize=7.6, width=0.6, length=2.3, pad=2)
            ax.grid(False)
            if col_idx == 0:
                ax.set_ylabel("y north of NR center (km)", fontsize=9.5, labelpad=4)
            if row_idx == 0:
                ax.set_title(contrast["column_title"], fontsize=9.9, pad=5)
            add_panel_label(ax, next(letters))
            ax._mwr_cbar = (im, "MSE reduction (K$^2$)", limit)
    fig.canvas.draw()
    for row_idx in range(2):
        for col_idx in range(3):
            ax = axes[row_idx][col_idx]
            im, label, limit = ax._mwr_cbar
            add_panel_colorbar(fig, ax, im, label, limit, gap_in=0.24, height_in=0.08)
            del ax._mwr_cbar
    fig.text(0.552, 0.018, "x east of NR center (km)",
             ha="center", va="bottom", fontsize=10.0)
    add_row_labels(fig, axes, VARIABLES, x=0.022)
    return save_figure(fig, out_dir, "fig4_spatial")


def write_fig4_tables(reduction: np.ndarray, counts: np.ndarray, out_dir: Path):
    summary_rows = []
    color_limits = np.empty((len(VARIABLES), len(CONTRASTS)), dtype=float)
    for var_idx, var in enumerate(VARIABLES):
        for c_idx, contrast in enumerate(CONTRASTS):
            comp = reduction[var_idx, c_idx]
            count = counts[var_idx, c_idx]
            limit = symmetric_color_limit(comp)
            color_limits[var_idx, c_idx] = limit
            finite = comp[np.isfinite(comp)]
            summary_rows.append({
                "variable": var,
                "column": c_idx + 1,
                "contrast": contrast["key"],
                "color_limit_k2": limit,
                "min_valid_times_required": MIN_VALID_TIMES,
                "total_times": N_TIMES,
                "n_valid_times_min": int(count.min()),
                "n_valid_times_max": int(count.max()),
                "n_cells_composite": int(finite.size),
                "mean_mse_reduction_k2": float(np.mean(finite)) if finite.size else np.nan,
                "min_mse_reduction_k2": float(np.min(finite)) if finite.size else np.nan,
                "max_mse_reduction_k2": float(np.max(finite)) if finite.size else np.nan,
            })
    summary_path = out_dir / "fig4_spatial_summary.csv"
    pd.DataFrame.from_records(summary_rows).to_csv(summary_path, index=False)
    npz_path = out_dir / "fig4_spatial_composites.npz"
    np.savez_compressed(
        npz_path,
        x_km=MAP_CENTERS_KM,
        y_km=MAP_CENTERS_KM,
        mse_reduction_k2=reduction,
        n_valid_times=counts,
        color_limits_k2=color_limits,
        variables=np.array(VARIABLES),
        contrast_keys=np.array([c["key"] for c in CONTRASTS]),
        min_valid_times=np.int16(MIN_VALID_TIMES),
        total_times=np.int16(N_TIMES),
    )
    return summary_path, npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True,
                        help="Directory with t2_rmse_timeseries.csv and tsk_rmse_timeseries.csv")
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="Directory with 0030.npz ... 0900.npz cache files")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output directory for figures and source tables")
    args = parser.parse_args()

    csv_lookup, cache = load_inputs(args.csv_dir, args.cache_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig1_df = compute_fig1_table(csv_lookup)
    fig1_csv = args.out_dir / "fig1_contributions.csv"
    fig1_df.to_csv(fig1_csv, index=False)
    plot_fig1(fig1_df, args.out_dir)

    fig2_values, fig2_df = compute_fig2(cache)
    fig2_csv = args.out_dir / "fig2_radius_time.csv"
    fig2_df.to_csv(fig2_csv, index=False)
    plot_fig2(fig2_values, args.out_dir)

    fig3_df = compute_fig3_table(cache)
    fig3_csv = args.out_dir / "fig3_ensemble.csv"
    fig3_df.to_csv(fig3_csv, index=False)
    plot_fig3(fig3_df, args.out_dir)

    fig4_reduction, fig4_counts = compute_fig4(cache)
    fig4_summary, fig4_npz = write_fig4_tables(
        fig4_reduction, fig4_counts, args.out_dir
    )
    plot_fig4(fig4_reduction, args.out_dir)

    for path in (
        fig1_csv, fig2_csv, fig3_csv, fig4_summary, fig4_npz,
        args.out_dir / "fig1_contributions.png", args.out_dir / "fig1_contributions.pdf",
        args.out_dir / "fig2_radius_time.png", args.out_dir / "fig2_radius_time.pdf",
        args.out_dir / "fig3_ensemble.png", args.out_dir / "fig3_ensemble.pdf",
        args.out_dir / "fig4_spatial.png", args.out_dir / "fig4_spatial.pdf",
    ):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
