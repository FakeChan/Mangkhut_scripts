#!/usr/bin/env python3
"""Plot pathway figures (fig5-fig7) from files already present in --out-dir."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

CYCLES = (0, 3, 6)
CYCLE_TITLES = {0: "00 UTC", 3: "03 UTC", 6: "06 UTC"}
FILTERS = ("EAKF", "QCF_RHF")
DIFF_LABEL = "QCF_RHF − EAKF"
RADIUS_KM = 150.0
MAP_EXTENT_KM = 160.0
COLOR_PERCENTILE = 98.0

VARIABLES = ("OM_TMP", "TSK", "HFX", "T2")
VARIABLE_UNITS = {"OM_TMP": "K", "TSK": "K", "HFX": "W m$^{-2}$", "T2": "K"}
VARIABLE_NOTES = {"OM_TMP": "ocean", "TSK": "ocean", "HFX": "ocean",
                  "T2": "not ocean-only"}
COUPLINGS = ("WC", "SC")
COUPLING_EXPERIMENT = {
    "WC": "6mem_oceanAssim0Run1",
    "SC": "6mem_oceanAssim1Run1",
}
# Mirrored from plot_cycle_rmse_times.py.
EXP_COLORS = {
    "6mem_oceanAssim0Run0": "#0072B2",
    "6mem_oceanAssim0Run1": "#D55E00",
    "6mem_oceanAssim1Run1": "#009E73",
}
FILTER_LINESTYLES = {"EAKF": "-", "QCF_RHF": (0, (5, 2))}
FILTER_MARKERS = {"EAKF": "o", "QCF_RHF": "s"}
LEADS = tuple(np.round(np.arange(0.0, 3.0 + 1e-9, 0.5), 1))
LEAD0_ONLY_VARIABLE = "OM_TMP"

DIVERGING_CMAP = plt.get_cmap("RdBu").copy()
DIVERGING_CMAP.set_bad("#E6E6E6")

FIG5_COLUMNS = ("cycle", "filter", "raw_id", "x", "y", "radius", "corr",
                "kept", "qc", "used", "cov", "innovation")
FIG6_KEYS = ("x", "y", "nr", "prior", "analysis", "increment", "gain")
FIG6_STACK_KEYS = ("prior", "analysis", "increment", "gain")
FIG7_COLUMNS = ("cycle", "lead", "coupling", "filter", "variable",
                "rmse", "npoints", "n_members")


def _require_columns(df: pd.DataFrame, columns, path: Path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")


def _numeric_column(df: pd.DataFrame, col: str, path: Path) -> np.ndarray:
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite {col} values")
    return values


def _integer_column(df: pd.DataFrame, col: str, path: Path) -> np.ndarray:
    values = _numeric_column(df, col, path)
    if not np.all(np.isclose(values, np.round(values))):
        raise ValueError(f"{path}: non-integer {col} values")
    return np.round(values).astype(int)


def load_sites(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing sites CSV: {path}")
    df = pd.read_csv(path, dtype={"raw_id": str, "filter": str})
    _require_columns(df, FIG5_COLUMNS, path)
    df = df.copy()
    for col in ("filter", "raw_id"):
        df[col] = df[col].astype(str).str.strip()
    if (df["raw_id"] == "").any() or (df["raw_id"] == "nan").any():
        raise ValueError(f"{path}: empty raw_id values")
    df["filter"] = df["filter"].astype(str).str.strip()
    if not set(df["filter"]).issubset(set(FILTERS)):
        raise ValueError(f"{path}: unexpected filter values {sorted(set(df['filter']))}")
    df["cycle"] = _integer_column(df, "cycle", path)
    if not set(df["cycle"]).issubset(set(CYCLES)):
        raise ValueError(f"{path}: unexpected cycle values {sorted(set(df['cycle']))}")
    for col in ("x", "y", "radius", "corr"):
        df[col] = _numeric_column(df, col, path)
    if (df["radius"] < 0).any():
        raise ValueError(f"{path}: negative radius values")
    for col in ("kept", "used"):
        vals = _integer_column(df, col, path)
        if not set(vals).issubset({0, 1}):
            raise ValueError(f"{path}: {col} must contain only 0/1")
        df[col] = vals
    if df.duplicated(subset=["cycle", "filter", "raw_id"]).any():
        raise ValueError(f"{path}: duplicate cycle/filter/raw_id rows")
    return df


def pair_sites(sites: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Join EAKF and QCF_RHF clear-sky sites by raw_id and check x/y agree."""
    frames = []
    for cycle in CYCLES:
        sub = sites[sites["cycle"] == cycle]
        e = sub[sub["filter"] == "EAKF"].set_index("raw_id")
        q = sub[sub["filter"] == "QCF_RHF"].set_index("raw_id")
        if e.empty or q.empty:
            raise ValueError(f"{path}: missing EAKF or QCF_RHF rows for cycle {cycle}")
        common = e.index.intersection(q.index, sort=False)
        if len(common) == 0:
            raise ValueError(f"{path}: no paired EAKF/QCF_RHF sites at cycle {cycle}")
        e = e.loc[common]
        q = q.loc[common]
        if not (np.allclose(e["x"], q["x"], rtol=0.0, atol=1e-3)
                and np.allclose(e["y"], q["y"], rtol=0.0, atol=1e-3)):
            raise ValueError(f"{path}: paired site x/y mismatch at cycle {cycle}")
        frames.append(pd.DataFrame({
            "cycle": cycle,
            "raw_id": common.to_numpy(),
            "x": e["x"].to_numpy(dtype=float),
            "y": e["y"].to_numpy(dtype=float),
            "radius": e["radius"].to_numpy(dtype=float),
            "corr_eakf": e["corr"].to_numpy(dtype=float),
            "corr_qcf": q["corr"].to_numpy(dtype=float),
            "used_eakf": e["used"].to_numpy(dtype=int),
            "used_qcf": q["used"].to_numpy(dtype=int),
            "kept_eakf": e["kept"].to_numpy(dtype=int),
            "kept_qcf": q["kept"].to_numpy(dtype=int),
        }))
    paired = pd.concat(frames, ignore_index=True)
    paired["corr_diff"] = paired["corr_qcf"] - paired["corr_eakf"]
    return paired


def load_fig6(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing fig6 NPZ: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            missing = [k for k in FIG6_KEYS if k not in npz.files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            raw = {k: np.asarray(npz[k]) for k in FIG6_KEYS}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{path}: failed to read NPZ: {exc}") from exc

    x = np.asarray(raw["x"], dtype=float)
    y = np.asarray(raw["y"], dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError(f"{path}: x and y must be 2D arrays with equal shape")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"{path}: non-finite x/y values")
    shape = x.shape
    data: dict[str, np.ndarray] = {"x": x, "y": y}
    nr = np.asarray(raw["nr"], dtype=float)
    if nr.shape != shape:
        raise ValueError(f"{path}: nr shape {nr.shape} != expected {shape}")
    data["nr"] = nr
    for key in FIG6_STACK_KEYS:
        arr = np.asarray(raw[key], dtype=float)
        if arr.shape != (2,) + shape:
            raise ValueError(
                f"{path}: {key} shape {arr.shape} != expected {(2,) + shape}")
        data[key] = arr
    return data


def load_series(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing series CSV: {path}")
    df = pd.read_csv(path, dtype={"coupling": str, "filter": str, "variable": str})
    _require_columns(df, FIG7_COLUMNS, path)
    df = df.copy()
    for col in ("coupling", "filter", "variable"):
        df[col] = df[col].astype(str).str.strip()
    if not set(df["coupling"]).issubset(set(COUPLINGS)):
        raise ValueError(f"{path}: unexpected coupling values {sorted(set(df['coupling']))}")
    if not set(df["filter"]).issubset(set(FILTERS)):
        raise ValueError(f"{path}: unexpected filter values {sorted(set(df['filter']))}")
    if not set(df["variable"]).issubset(set(VARIABLES)):
        raise ValueError(f"{path}: unexpected variable values {sorted(set(df['variable']))}")
    df["cycle"] = _integer_column(df, "cycle", path)
    if not set(df["cycle"]).issubset(set(CYCLES)):
        raise ValueError(f"{path}: unexpected cycle values {sorted(set(df['cycle']))}")
    leads = _numeric_column(df, "lead", path)
    lead_grid = np.asarray(LEADS, dtype=float)
    nearest_idx = np.argmin(np.abs(leads[:, None] - lead_grid[None, :]), axis=1)
    nearest = np.abs(leads - lead_grid[nearest_idx])
    if not (nearest <= 1e-6).all():
        raise ValueError(f"{path}: lead values must be in {list(LEADS)}")
    df["lead"] = lead_grid[nearest_idx]
    df["rmse"] = _numeric_column(df, "rmse", path)
    for col, minimum in (("npoints", 0), ("n_members", 1)):
        vals = _integer_column(df, col, path)
        if (vals < minimum).any():
            raise ValueError(f"{path}: {col} must be >= {minimum}")
        df[col] = vals
    if df.duplicated(subset=["cycle", "lead", "coupling", "filter", "variable"]).any():
        raise ValueError(f"{path}: duplicate cycle/lead/coupling/filter/variable rows")
    zero = np.isclose(df["lead"], 0.0)
    if (zero & (df["variable"] != LEAD0_ONLY_VARIABLE)).any():
        raise ValueError(
            f"{path}: lead 0 rows are only allowed for {LEAD0_ONLY_VARIABLE}")
    return df


def robust_symmetric_limit(values, percentile: float = COLOR_PERCENTILE) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    limit = float(np.percentile(np.abs(arr), percentile))
    if not np.isfinite(limit) or limit <= 0.0:
        return 1.0
    return limit


def finite_values(*arrays) -> np.ndarray:
    parts = []
    for arr in arrays:
        a = np.asarray(arr, dtype=float).ravel()
        a = a[np.isfinite(a)]
        if a.size:
            parts.append(a)
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def format_colorbar_tick(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    return f"{value:.2g}"


def symmetric_ticks(limit: float) -> list[float]:
    locator = MaxNLocator(nbins=4, symmetric=True)
    tol = limit * (1.0 + 1e-9)
    ticks = [float(v) for v in locator.tick_values(-limit, limit)
             if -tol <= v <= tol]
    ticks = sorted({round(v, 12) for v in ticks} | {0.0})
    if len(ticks) < 2:
        ticks = [-limit, 0.0, limit]
    return ticks


def symmetric_axis_ticks(extent: float) -> list[float]:
    if extent <= 200.0:
        return [v for v in (-150.0, -100.0, -50.0, 0.0, 50.0, 100.0, 150.0)
                if abs(v) <= extent + 1e-9]
    locator = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
    ticks = [float(v) for v in locator.tick_values(-extent, extent)
             if -extent <= v <= extent]
    return ticks or [-extent, 0.0, extent]


def add_panel_colorbar(fig, ax, mappable, label: str, ticks,
                       gap_in: float = 0.20, height_in: float = 0.075):
    pos = ax.get_position()
    fig_h = fig.get_figheight()
    gap = gap_in / fig_h
    height = height_in / fig_h
    cax = fig.add_axes([pos.x0, pos.y0 - gap - height, pos.width, height])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both")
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


def style_map_axes(ax, extent: float, *, show_ylabel: bool) -> None:
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_aspect("equal", adjustable="box")
    ticks = symmetric_axis_ticks(extent)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=7.4, width=0.6, length=2.3, pad=2)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("0.35")
        spine.set_linewidth(0.65)
    if show_ylabel:
        ax.set_ylabel("y north of storm center (km)", fontsize=9.0, labelpad=4)


def draw_storm_reference(ax) -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(RADIUS_KM * np.cos(theta), RADIUS_KM * np.sin(theta),
            color="0.25", linewidth=0.6, alpha=0.8, zorder=4)
    ax.plot([0.0], [0.0], marker="+", markersize=5.0,
            color="0.12", markeredgewidth=0.8, linestyle="none", zorder=5)


def add_panel_label(ax, letter: str) -> None:
    ax.text(-0.01, 1.015, f"({letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=11.2, fontweight="bold")


def add_row_labels(fig, axes, labels, x: float = 0.022,
                   fontsize: float = 10.5) -> None:
    for row_idx, label in enumerate(labels):
        pos = axes[row_idx][0].get_position()
        fig.text(x, 0.5 * (pos.y0 + pos.y1), label, rotation=90,
                 ha="center", va="center", fontsize=fontsize, fontweight="bold")


def save_figure(fig, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def site_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", linestyle="none", markeredgecolor="0.35",
               markerfacecolor="0.65", markersize=5.5, markeredgewidth=0.4,
               label="Paired clear-sky site"),
        Line2D([0], [0], marker="o", linestyle="none", markeredgecolor="black",
               markerfacecolor="0.65", markersize=5.5, markeredgewidth=0.9,
               label="Used after DART QC (outlined; both filters for Δr)"),
        Line2D([0], [0], color="0.25", linewidth=0.8, label="150 km radius"),
        Line2D([0], [0], marker="+", linestyle="none", color="0.12",
               markersize=6.0, markeredgewidth=0.9, label="Storm center"),
    ]


def plot_fig5_correlation(paired: pd.DataFrame, out_dir: Path):
    corr_limit = robust_symmetric_limit(
        finite_values(paired["corr_eakf"], paired["corr_qcf"]), 100.0)
    diff_limit = robust_symmetric_limit(finite_values(paired["corr_diff"]), 100.0)
    max_coord = float(np.max(np.abs(
        paired[["x", "y"]].to_numpy(dtype=float)))) if len(paired) else 0.0
    extent = max(MAP_EXTENT_KM, max_coord * 1.08)

    fig, axes = plt.subplots(3, 3, figsize=(10.8, 11.6), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.875, bottom=0.085,
                        wspace=0.30, hspace=0.42)
    letters = iter("abcdefghi")
    rows = (
        ("corr_eakf", "used_eakf", "EAKF", "Pearson r (prior OM_TMP vs LACC Ch4)"),
        ("corr_qcf", "used_qcf", "QCF_RHF", "Pearson r (prior OM_TMP vs LACC Ch4)"),
        ("corr_diff", None, "QCF_RHF − EAKF", "Δr (QCF_RHF − EAKF)"),
    )
    for row_idx, (col, used_col, _, cbar_label) in enumerate(rows):
        lim = diff_limit if row_idx == 2 else corr_limit
        for col_idx, cycle in enumerate(CYCLES):
            ax = axes[row_idx][col_idx]
            style_map_axes(ax, extent, show_ylabel=(col_idx == 0))
            sub = paired[paired["cycle"] == cycle]
            values = sub[col].to_numpy(dtype=float)
            if used_col is None:
                used = ((sub["used_eakf"].to_numpy(dtype=int) == 1)
                        & (sub["used_qcf"].to_numpy(dtype=int) == 1))
            else:
                used = sub[used_col].to_numpy(dtype=int) == 1
            mesh = ax.scatter(
                sub["x"], sub["y"], c=values, cmap=DIVERGING_CMAP,
                vmin=-lim, vmax=lim, s=28.0, edgecolors="0.7",
                linewidths=0.35, zorder=3,
            )
            if used.any():
                ax.scatter(
                    sub["x"].to_numpy(dtype=float)[used],
                    sub["y"].to_numpy(dtype=float)[used],
                    facecolors="none", edgecolors="black", linewidths=0.85,
                    s=28.0, zorder=4,
                )
            draw_storm_reference(ax)
            if (row_idx == 2 and cycle == 0
                    and np.allclose(sub["corr_eakf"], sub["corr_qcf"],
                                    rtol=0.0, atol=1e-12)):
                ax.text(
                    0.5, 0.5, "00 UTC\nΔr = 0",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color="0.08",
                    bbox=dict(facecolor="white", edgecolor="0.45",
                              linewidth=0.6, alpha=0.92,
                              boxstyle="round,pad=0.28"),
                    zorder=10,
                )
            if row_idx == 0:
                ax.set_title(CYCLE_TITLES[cycle], fontsize=10.0, pad=6)
            add_panel_label(ax, next(letters))
            ax._pathway_cbar = (mesh, cbar_label, lim)

    fig.suptitle(
        "Prior OM_TMP vs LACC Ch4 Pearson correlation at paired clear-sky sites "
        "(WRF d01, storm-centered)",
        fontsize=11.5, fontweight="bold", y=0.985)
    fig.legend(handles=site_legend_handles(), loc="upper center",
               bbox_to_anchor=(0.55, 0.952), ncol=4, frameon=False,
               fontsize=7.8, handlelength=1.6, handletextpad=0.5,
               columnspacing=1.0)
    fig.canvas.draw()
    for ax in axes.flat:
        mesh, label, lim = ax._pathway_cbar
        add_panel_colorbar(fig, ax, mesh, label, symmetric_ticks(lim),
                           gap_in=0.20, height_in=0.075)
        del ax._pathway_cbar
    add_row_labels(fig, axes, ("EAKF", "QCF_RHF", "QCF_RHF − EAKF"),
                   x=0.025, fontsize=10.5)
    fig.text(
        0.55, 0.012,
        "WRF domain d01; x east / y north of storm center (km); all paired "
        "original clear-sky sites are shown; pale edge = unselected site; "
        "black outline = used after DART QC (both filters for Δr).",
        ha="center", va="bottom", fontsize=7.4, color="0.25")
    return save_figure(fig, out_dir, "fig5_correlation")


def _masked_field(data: dict[str, np.ndarray], field: np.ndarray) -> np.ndarray:
    """Keep native valid data only: finite nr and finite field."""
    nr = np.asarray(data["nr"], dtype=float)
    field = np.asarray(field, dtype=float)
    return np.where(np.isfinite(nr) & np.isfinite(field), field, np.nan)


def native_mean(field: np.ndarray) -> float:
    vals = np.asarray(field, dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else float("nan")


def mean_gain_label(field: np.ndarray, diff: bool = False) -> str:
    prefix = "Mean ΔG" if diff else "Mean G"
    mean = native_mean(field)
    if not np.isfinite(mean):
        return f"{prefix} = n/a"
    return f"{prefix} = {mean:.3g} K$^2$"


def used_site_xy(paired: pd.DataFrame, cycle: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    sub = paired[paired["cycle"] == cycle]
    in_disk = sub["radius"].to_numpy(dtype=float) <= RADIUS_KM + 1e-9
    if mode == "EAKF":
        used = sub["used_eakf"].to_numpy(dtype=int) == 1
    elif mode == "QCF_RHF":
        used = sub["used_qcf"].to_numpy(dtype=int) == 1
    else:
        used = ((sub["used_eakf"].to_numpy(dtype=int) == 1)
                & (sub["used_qcf"].to_numpy(dtype=int) == 1))
    sel = in_disk & used
    return (sub["x"].to_numpy(dtype=float)[sel],
            sub["y"].to_numpy(dtype=float)[sel])


def overlay_used_sites(ax, x: np.ndarray, y: np.ndarray) -> None:
    if len(x):
        ax.plot(x, y, linestyle="none", marker="o", markersize=2.6,
                markerfacecolor="none", markeredgecolor="black",
                markeredgewidth=0.55, zorder=7)


def _draw_map_panel(ax, data: dict[str, np.ndarray], field: np.ndarray,
                    lim: float, cbar_label: str, mean_label: str | None,
                    title: str | None, letter: str, *,
                    show_ylabel: bool,
                    sites: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    style_map_axes(ax, MAP_EXTENT_KM, show_ylabel=show_ylabel)
    mesh = ax.pcolormesh(
        data["x"], data["y"], field, cmap=DIVERGING_CMAP,
        vmin=-lim, vmax=lim, shading="auto", rasterized=True, zorder=2,
    )
    draw_storm_reference(ax)
    if sites is not None:
        overlay_used_sites(ax, *sites)
    if title is not None:
        ax.set_title(title, fontsize=10.0, pad=6)
    if mean_label is not None:
        ax.text(0.03, 0.97, mean_label, transform=ax.transAxes,
                ha="left", va="top", fontsize=7.4, color="0.10",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.4),
                zorder=9)
    add_panel_label(ax, letter)
    ax._pathway_cbar = (mesh, cbar_label, lim)


def _finish_map_figure(fig, axes, row_labels, out_dir: Path, stem: str,
                       *, x: float = 0.025, fontsize: float = 10.5) -> tuple[Path, Path]:
    fig.canvas.draw()
    for ax in axes.flat:
        mesh, label, lim = ax._pathway_cbar
        add_panel_colorbar(fig, ax, mesh, label, symmetric_ticks(lim),
                           gap_in=0.20, height_in=0.075)
        del ax._pathway_cbar
    add_row_labels(fig, axes, row_labels, x=x, fontsize=fontsize)
    return save_figure(fig, out_dir, stem)


def plot_fig6_gain(fig6: dict[int, dict[str, np.ndarray]],
                   paired: pd.DataFrame, out_dir: Path):
    fields: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for cycle in CYCLES:
        data = fig6[cycle]
        g0 = _masked_field(data, data["gain"][0])
        g1 = _masked_field(data, data["gain"][1])
        fields[cycle] = (g0, g1, g1 - g0)
    gain_limit = robust_symmetric_limit(
        finite_values(*(fields[c][0] for c in CYCLES),
                      *(fields[c][1] for c in CYCLES)))
    diff_limit = robust_symmetric_limit(
        finite_values(*(fields[c][2] for c in CYCLES)))

    fig, axes = plt.subplots(3, 3, figsize=(10.8, 11.6), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.875, bottom=0.085,
                        wspace=0.30, hspace=0.42)
    letters = iter("abcdefghi")
    col_titles = ("EAKF", "QCF_RHF", "QCF_RHF − EAKF")
    for row_idx, cycle in enumerate(CYCLES):
        data = fig6[cycle]
        panels = (
            (fields[cycle][0], gain_limit, "Gain G (K$^2$)", False, "EAKF"),
            (fields[cycle][1], gain_limit, "Gain G (K$^2$)", False, "QCF_RHF"),
            (fields[cycle][2], diff_limit, "Gain difference ΔG (K$^2$)", True,
             "common"),
        )
        for col_idx, (field, lim, cbar_label, is_diff, mode) in enumerate(panels):
            ax = axes[row_idx][col_idx]
            _draw_map_panel(
                ax, data, field, lim, cbar_label,
                mean_gain_label(field, diff=is_diff),
                col_titles[col_idx] if row_idx == 0 else None,
                next(letters), show_ylabel=(col_idx == 0),
                sites=used_site_xy(paired, cycle, mode),
            )
    fig.suptitle(
        "OM_TMP analysis gain on the native d02 grid (150 km storm-centered disk)",
        fontsize=11.5, fontweight="bold", y=0.985)
    gain_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="black", markersize=4.5, markeredgewidth=0.7,
               label="Used site (hollow ring; both filters for ΔG)"),
        Line2D([0], [0], color="0.25", linewidth=0.8, label="150 km radius"),
        Line2D([0], [0], marker="+", linestyle="none", color="0.12",
               markersize=6.0, markeredgewidth=0.9, label="Storm center"),
    ]
    fig.legend(handles=gain_handles, loc="upper center",
               bbox_to_anchor=(0.55, 0.952), ncol=3, frameon=False,
               fontsize=7.8, handlelength=1.6, handletextpad=0.5,
               columnspacing=1.2)
    fig.text(
        0.55, 0.012,
        "WRF domain d02; x east / y north of storm center (km); blue "
        "(positive) = gain improvement; difference panels use their own "
        "symmetric scale.",
        ha="center", va="bottom", fontsize=7.4, color="0.25")
    return _finish_map_figure(
        fig, axes, (CYCLE_TITLES[0], CYCLE_TITLES[3], CYCLE_TITLES[6]),
        out_dir, "fig6_gain")


def plot_fig6_00_detail(data: dict[str, np.ndarray], out_dir: Path):
    inc0 = _masked_field(data, data["increment"][0])
    inc1 = _masked_field(data, data["increment"][1])
    g0 = _masked_field(data, data["gain"][0])
    g1 = _masked_field(data, data["gain"][1])
    inc_diff = inc1 - inc0
    g_diff = g1 - g0
    inc_limit = robust_symmetric_limit(finite_values(inc0, inc1))
    inc_diff_limit = robust_symmetric_limit(finite_values(inc_diff))
    gain_limit = robust_symmetric_limit(finite_values(g0, g1))
    gain_diff_limit = robust_symmetric_limit(finite_values(g_diff))

    rows = (
        (
            (inc0, inc_limit, "Analysis increment (K)", "EAKF"),
            (inc1, inc_limit, "Analysis increment (K)", "QCF_RHF"),
            (inc_diff, inc_diff_limit, "Increment difference (K)", "QCF_RHF − EAKF"),
        ),
        (
            (g0, gain_limit, "Gain G (K$^2$)", "EAKF"),
            (g1, gain_limit, "Gain G (K$^2$)", "QCF_RHF"),
            (g_diff, gain_diff_limit, "Gain difference ΔG (K$^2$)",
             "QCF_RHF − EAKF"),
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.9), squeeze=False)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.885, bottom=0.135,
                        wspace=0.30, hspace=0.48)
    letters = iter("abcdef")
    for row_idx, row in enumerate(rows):
        for col_idx, (field, lim, cbar_label, title) in enumerate(row):
            ax = axes[row_idx][col_idx]
            _draw_map_panel(
                ax, data, field, lim, cbar_label, None,
                title if row_idx == 0 else None, next(letters),
                show_ylabel=(col_idx == 0),
            )
    fig.suptitle(
        "00 UTC OM_TMP analysis increment and gain on the native d02 grid "
        "(150 km storm-centered disk)",
        fontsize=11.5, fontweight="bold", y=0.985)
    fig.text(
        0.55, 0.015,
        "WRF domain d02; x east / y north of storm center (km); "
        "G = (prior − NR)$^2$ − (analysis − NR)$^2$.\n"
        "Blue = positive: gain > 0 means improvement; increment > 0 means "
        "warming. Difference panels use their own symmetric scale.",
        ha="center", va="bottom", fontsize=7.3, color="0.25")
    return _finish_map_figure(
        fig, axes, ("Analysis increment (K)", "Gain G (K$^2$)"),
        out_dir, "fig6_00_detail", x=0.028, fontsize=10.2)


def plot_fig7_evolution(df: pd.DataFrame, out_dir: Path):
    fig, axes = plt.subplots(
        len(VARIABLES), len(CYCLES), figsize=(10.8, 10.9), squeeze=False,
        sharex="col", sharey="row",
    )
    fig.subplots_adjust(left=0.125, right=0.985, top=0.84, bottom=0.105,
                        hspace=0.32, wspace=0.14)
    letters = iter("abcdefghijkl")
    handles: list[Line2D] = []
    labels: list[str] = []
    lead_ticks = list(LEADS)
    lead_labels = ["0" if abs(v) < 1e-12 else f"{v:g}" for v in lead_ticks]

    for row_idx, var in enumerate(VARIABLES):
        sub_var = df[df["variable"] == var]
        vals = sub_var["rmse"].to_numpy(dtype=float)
        if vals.size:
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            span = vmax - vmin
            pad = 0.08 * span if span > 0.0 else max(0.05 * abs(vmax), 0.5)
            ylo, yhi = vmin - pad, vmax + pad
            if ylo < 0.0 and vmin >= 0.0:
                ylo = 0.0
        else:
            ylo, yhi = 0.0, 1.0
        for col_idx, cycle in enumerate(CYCLES):
            ax = axes[row_idx][col_idx]
            style_curve_axes(ax)
            ax.set_xlim(-0.1, 3.1)
            ax.set_xticks(lead_ticks)
            ax.set_xticklabels(lead_labels)
            ax.set_ylim(ylo, yhi)
            ax.tick_params(axis="x",
                           labelbottom=(row_idx == len(VARIABLES) - 1))
            ax.tick_params(axis="y", labelleft=(col_idx == 0))
            ax.axvline(0.0, color="0.45", linewidth=0.7, linestyle="--",
                       alpha=0.8, zorder=1)
            sub = df[(df["variable"] == var) & (df["cycle"] == cycle)]
            for coupling in COUPLINGS:
                color = EXP_COLORS[COUPLING_EXPERIMENT[coupling]]
                for filt in FILTERS:
                    s = sub[(sub["coupling"] == coupling)
                            & (sub["filter"] == filt)].sort_values("lead")
                    if s.empty:
                        continue
                    line, = ax.plot(
                        s["lead"], s["rmse"], color=color,
                        linestyle=FILTER_LINESTYLES[filt],
                        marker=FILTER_MARKERS[filt], markersize=3.2,
                        linewidth=1.7, dash_capstyle="butt",
                        label=f"{coupling}-{filt}", zorder=3,
                    )
                    if row_idx == 0 and col_idx == 0:
                        handles.append(line)
                        labels.append(f"{coupling}-{filt}")
            if row_idx == 0:
                ax.set_title(CYCLE_TITLES[cycle], fontsize=10.0, pad=6)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{var} ({VARIABLE_NOTES[var]})\n"
                    f"Ensemble-mean RMSE ({VARIABLE_UNITS[var]})",
                    fontsize=9.0, labelpad=5)
            if row_idx == len(VARIABLES) - 1:
                ax.set_xlabel("Forecast lead time (h)", fontsize=9.4, labelpad=4)
            add_panel_label(ax, next(letters))

    fig.suptitle(
        "Ensemble-mean RMSE evolution by cycle, coupling and filter "
        "(WRF d02, Mangkhut 2018)",
        fontsize=11.5, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.55, 0.945), ncol=4, frameon=False,
               fontsize=8.4, handlelength=2.8, handletextpad=0.5,
               columnspacing=1.4)
    fig.text(
        0.55, 0.015,
        "WRF domain d02; Lead 0 h contains only OM_TMP analysis (no forecast; "
        "TSK, HFX and T2 start at 0.5 h). Ocean-only RMSE except T2 "
        "(not ocean-only).",
        ha="center", va="bottom", fontsize=7.4, color="0.25")
    return save_figure(fig, out_dir, "fig7_evolution")


INTERACTION_COLUMNS = ("variable", "cycle", "lead", "advantage_wc",
                       "advantage_sc", "advantage_sc_minus_wc")


def compute_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """Filter advantage (EAKF RMSE - QCF_RHF RMSE) within WC and SC."""
    rows = []
    for var in VARIABLES:
        for cycle in CYCLES:
            sub = df[(df["variable"] == var) & (df["cycle"] == cycle)]
            for lead in sorted(sub["lead"].unique()):
                at_lead = sub[np.isclose(sub["lead"], lead)]
                if at_lead.empty:
                    continue

                def advantage(coupling: str) -> float:
                    e = at_lead[(at_lead["coupling"] == coupling)
                                & (at_lead["filter"] == "EAKF")]["rmse"]
                    q = at_lead[(at_lead["coupling"] == coupling)
                                & (at_lead["filter"] == "QCF_RHF")]["rmse"]
                    if len(e) == 1 and len(q) == 1:
                        return float(e.iloc[0] - q.iloc[0])
                    return float("nan")

                adv_wc = advantage("WC")
                adv_sc = advantage("SC")
                diff = (adv_sc - adv_wc
                        if np.isfinite(adv_wc) and np.isfinite(adv_sc)
                        else float("nan"))
                rows.append({
                    "variable": var,
                    "cycle": int(cycle),
                    "lead": float(lead),
                    "advantage_wc": adv_wc,
                    "advantage_sc": adv_sc,
                    "advantage_sc_minus_wc": diff,
                })
    return pd.DataFrame.from_records(rows, columns=list(INTERACTION_COLUMNS))


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, required=True,
        help="Directory containing fig5_sites.csv, fig6_00/03/06.npz and "
             "fig7_series.csv; figures and fig7_interaction.csv are written here",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    sites_path = out_dir / "fig5_sites.csv"
    sites = load_sites(sites_path)
    paired = pair_sites(sites, sites_path)
    fig6 = {cycle: load_fig6(out_dir / f"fig6_{cycle:02d}.npz")
            for cycle in CYCLES}
    series = load_series(out_dir / "fig7_series.csv")

    paths: list[Path] = []
    paths.extend(plot_fig5_correlation(paired, out_dir))
    paths.extend(plot_fig6_gain(fig6, paired, out_dir))
    paths.extend(plot_fig6_00_detail(fig6[0], out_dir))
    paths.extend(plot_fig7_evolution(series, out_dir))

    interaction = compute_interaction(series)
    interaction_path = out_dir / "fig7_interaction.csv"
    interaction.to_csv(interaction_path, index=False)
    paths.append(interaction_path)

    for path in paths:
        print(f"Saved {path}")
    return paths


if __name__ == "__main__":
    main()
