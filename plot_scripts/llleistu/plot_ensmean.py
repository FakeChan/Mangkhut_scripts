#!/usr/bin/env python3
"""Plot ensemble-mean-field MWR diagnostics from the mwr_ensmean cache + old ocean tables."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import plot_mwr

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

OCEAN_LABEL = "TSK (ocean)"
TABLE_VARIABLES = ("T2", OCEAN_LABEL)
DISPLAY_VARIABLES = ("T2 (EnsMean)", "TSK (ocean, EnsMean)")
METRIC_ID = "ensemble_mean_rmse_k"
ENSMEAN_TOL = 1e-7
INNER_RADIUS_KM = 150.0
N_GROUPS = len(plot_mwr.GROUP_SPECS)
EXPECTED_SCORE_COUNT = plot_mwr.N_TIMES * N_GROUPS * len(TABLE_VARIABLES)
ENSMEAN_KEYS = ("time", "ensmean_rmse", "radial", "maps", "metadata")
ENSMEAN_SHAPES = {
    "ensmean_rmse": (len(TABLE_VARIABLES), N_GROUPS),
    "radial": plot_mwr.CACHE_SHAPES["radial"],
    "maps": plot_mwr.CACHE_SHAPES["maps"],
}
BASELINE_EXPERIMENT = "oceanAssim0Run0"
BASELINE_FILTER = "EAKF"
BASELINE_GROUP = next(
    g["name"] for g in plot_mwr.GROUP_SPECS
    if (g["experiment"], g["filter"]) == (BASELINE_EXPERIMENT, BASELINE_FILTER)
)
FIG3_FILES = ("fig3_ensemble.png", "fig3_ensemble.pdf", "fig3_ensemble.csv")
STRING_COLUMNS = ("time", "experiment", "filter", "excluded_members", "source_cycle")
HOUR_BY_TIME = dict(zip(plot_mwr.EXPECTED_TIME_STRS, plot_mwr.TIME_HOURS))
SERIES_FILES = (
    (TABLE_VARIABLES[0], "t2"),
    (TABLE_VARIABLES[1], "tsk"),
)
OLD_FILE_VARIABLES = ("T2", "TSK")


def _read_csv(path: Path, string_columns: tuple[str, ...]) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing CSV file: {path}")
    return pd.read_csv(
        path, dtype={c: str for c in string_columns}, keep_default_na=False
    )


def load_old_table(path: Path) -> pd.DataFrame:
    """Read an old ocean T2/TSK table, preserving string metadata such as '033'."""
    path = Path(path)
    df = _read_csv(path, STRING_COLUMNS)
    missing = [c for c in ("time", "experiment", "filter", "rmse_k") if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.copy()
    for col in ("time", "experiment", "filter"):
        df[col] = df[col].astype(str)
    df["rmse_k"] = pd.to_numeric(df["rmse_k"], errors="coerce")
    if not np.isfinite(df["rmse_k"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite rmse_k values")

    expected_times = set(plot_mwr.EXPECTED_TIME_STRS)
    if set(df["time"]) != expected_times:
        raise ValueError(f"{path}: times do not match expected 18 UTC times")
    expected_groups = {(g["experiment"], g["filter"]) for g in plot_mwr.GROUP_SPECS}
    if set(zip(df["experiment"], df["filter"])) != expected_groups:
        raise ValueError(f"{path}: experiment/filter groups do not match expected groups")
    expected_rows = plot_mwr.N_TIMES * N_GROUPS
    if len(df) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, got {len(df)}")
    if df.duplicated(subset=["time", "experiment", "filter"]).any():
        raise ValueError(f"{path}: duplicate time/experiment/filter rows")
    return df


def load_fig3_ensemble(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = _read_csv(path, ("time", "variable", "experiment", "filter", "group", "coupling"))
    required = ["time", "variable", "experiment", "filter", "ensemble_mean_rmse_k"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.copy()
    for col in ("time", "variable", "experiment", "filter"):
        df[col] = df[col].astype(str)
    if "group" in df.columns:
        df["group"] = df["group"].astype(str)
    df["ensemble_mean_rmse_k"] = pd.to_numeric(
        df["ensemble_mean_rmse_k"], errors="coerce")
    if not np.isfinite(df["ensemble_mean_rmse_k"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite ensemble_mean_rmse_k values")

    if set(df["variable"]) != set(TABLE_VARIABLES):
        raise ValueError(
            f"{path}: variables {sorted(set(df['variable']))} != "
            f"expected {sorted(TABLE_VARIABLES)}")
    expected_rows = EXPECTED_SCORE_COUNT
    if len(df) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, got {len(df)}")
    expected_times = set(plot_mwr.EXPECTED_TIME_STRS)
    expected_groups = {(g["experiment"], g["filter"]) for g in plot_mwr.GROUP_SPECS}
    if set(df["time"]) != expected_times:
        raise ValueError(f"{path}: times do not match expected 18 UTC times")
    if set(zip(df["experiment"], df["filter"])) != expected_groups:
        raise ValueError(f"{path}: experiment/filter groups do not match expected groups")
    if df.duplicated(subset=["variable", "time", "experiment", "filter"]).any():
        raise ValueError(f"{path}: duplicate variable/time/experiment/filter rows")
    if "group" in df.columns:
        group_names = {(g["experiment"], g["filter"]): g["name"]
                       for g in plot_mwr.GROUP_SPECS}
        expected_names = [group_names[(e, f)]
                          for e, f in zip(df["experiment"], df["filter"])]
        if list(df["group"]) != expected_names:
            raise ValueError(f"{path}: group names do not match experiment/filter")
    for var in TABLE_VARIABLES:
        sub = df[df["variable"] == var]
        if (len(sub) != plot_mwr.N_TIMES * N_GROUPS
                or set(sub["time"]) != expected_times
                or set(zip(sub["experiment"], sub["filter"])) != expected_groups):
            raise ValueError(f"{path}: incomplete rows for variable {var!r}")
    return df


def fig3_lookups(fig3_df: pd.DataFrame) -> dict[str, dict[tuple[str, str, str], float]]:
    lookups = {}
    for var in TABLE_VARIABLES:
        sub = fig3_df[fig3_df["variable"] == var]
        lookups[var] = {
            (row.time, row.experiment, row.filter): float(row.ensemble_mean_rmse_k)
            for row in sub.itertuples(index=False)
        }
    return lookups


def build_timeseries_table(old_df: pd.DataFrame, lookup: dict, var_label: str) -> pd.DataFrame:
    """Replace rmse_k with ensemble-mean scores and recompute baseline/improvement."""
    keys = [(r.time, r.experiment, r.filter) for r in old_df.itertuples(index=False)]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate old CSV rows for {var_label}")
    lookup_keys = set(lookup)
    if set(keys) != lookup_keys:
        missing = sorted(set(keys) - lookup_keys)
        extra = sorted(lookup_keys - set(keys))
        raise ValueError(
            f"fig3 join mismatch for {var_label}: missing={missing[:3]}, extra={extra[:3]}")
    scores = np.asarray([lookup[k] for k in keys], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"non-finite ensemble_mean_rmse_k for {var_label}")

    baseline_by_time = {
        time_str: val for (time_str, exp, filt), val in lookup.items()
        if exp == BASELINE_EXPERIMENT and filt == BASELINE_FILTER
    }
    baseline = np.asarray(
        [baseline_by_time.get(r.time, np.nan) for r in old_df.itertuples(index=False)],
        dtype=float,
    )
    if not np.isfinite(baseline).all():
        raise ValueError(f"missing {BASELINE_GROUP} baseline score for {var_label}")

    out = old_df.copy()
    out["rmse_k"] = scores
    out["baseline_rmse_k"] = baseline
    improvement = np.full(len(out), np.nan, dtype=float)
    nonzero = baseline != 0.0
    improvement[nonzero] = 100.0 * (baseline[nonzero] - scores[nonzero]) / baseline[nonzero]
    out["improvement_percent"] = improvement
    out["metric"] = METRIC_ID
    return out


def load_ensmean_cache_file(path: Path, expected_time: str) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing ensemble-mean cache NPZ: {path}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            files = set(npz.files)
            missing = [key for key in ENSMEAN_KEYS if key not in files]
            if missing:
                raise ValueError(f"{path}: missing arrays {missing}")
            data = {key: np.asarray(npz[key]) for key in ENSMEAN_KEYS}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{path}: failed to read NPZ: {exc}") from exc

    actual_time = plot_mwr._time_scalar_string(data["time"], path)
    if actual_time != expected_time:
        raise ValueError(f"{path}: time {actual_time!r} != expected {expected_time!r}")
    for key, shape in ENSMEAN_SHAPES.items():
        if data[key].shape != shape:
            raise ValueError(
                f"{path}: {key} shape {data[key].shape} != expected {shape}")
        data[key] = np.asarray(data[key], dtype=float)
    if not np.isfinite(data["ensmean_rmse"]).all():
        raise ValueError(f"{path}: non-finite values in ensmean_rmse")
    if not np.isfinite(data["radial"]).all():
        raise ValueError(f"{path}: non-finite values in radial")
    return data


def load_ensmean_cache(cache_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    cache_dir = Path(cache_dir)
    return {
        time_str: load_ensmean_cache_file(
            cache_dir / plot_mwr.cache_filename(t), time_str)
        for t, time_str in zip(plot_mwr.EXPECTED_TIMES, plot_mwr.EXPECTED_TIME_STRS)
    }


def csv_lookup_from_tables(tables: dict[str, pd.DataFrame]) -> dict[str, dict]:
    return {
        var: {
            (r.time, r.experiment, r.filter): float(r.rmse_k)
            for r in tables[var].itertuples(index=False)
        }
        for var in TABLE_VARIABLES
    }


def cross_check_ensmean(csv_lookup: dict, cache: dict) -> None:
    checked = 0
    for var_idx, var in enumerate(TABLE_VARIABLES):
        lookup = csv_lookup[var]
        for time_str in plot_mwr.EXPECTED_TIME_STRS:
            npz_vals = cache[time_str]["ensmean_rmse"][var_idx]
            for g_idx, group in enumerate(plot_mwr.GROUP_SPECS):
                key = (time_str, group["experiment"], group["filter"])
                if key not in lookup:
                    raise ValueError(f"missing CSV score for {var} {key}")
                csv_val = float(lookup[key])
                npz_val = float(npz_vals[g_idx])
                diff = abs(csv_val - npz_val)
                if not (np.isfinite(csv_val) and np.isfinite(npz_val)) or diff > ENSMEAN_TOL:
                    raise ValueError(
                        f"ensemble-mean RMSE mismatch for {var} {time_str} "
                        f"{group['name']}: csv={csv_val!r}, npz={npz_val!r}, "
                        f"|diff|={diff!r} > {ENSMEAN_TOL}")
                checked += 1
    if checked != EXPECTED_SCORE_COUNT:
        raise ValueError(
            f"expected {EXPECTED_SCORE_COUNT} ensemble-mean scores, checked {checked}")


def plot_series(df: pd.DataFrame, value_col: str, ylabel: str, out_dir: Path,
                stem: str, percent: bool = False) -> tuple[Path, Path]:
    fig, ax = plot_mwr.plt.subplots(figsize=(9.0, 5.0))
    for g_idx, group in enumerate(plot_mwr.GROUP_SPECS):
        sub = df[(df["experiment"] == group["experiment"])
                 & (df["filter"] == group["filter"])].copy()
        sub["hour_utc"] = sub["time"].map(HOUR_BY_TIME)
        sub = sub.sort_values("hour_utc")
        ax.plot(
            sub["hour_utc"], pd.to_numeric(sub[value_col], errors="raise"),
            color=plot_mwr.GROUP_COLORS[g_idx],
            linestyle=plot_mwr.GROUP_LINESTYLES[g_idx],
            marker=plot_mwr.GROUP_MARKERS[g_idx], markersize=3.5,
            linewidth=2.1, label=group["name"], dash_capstyle="butt", zorder=3,
        )
    if percent:
        ax.axhline(0.0, color="0.35", linewidth=1.0, zorder=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    ax.set_xlim(0.2, 9.3)
    ax.set_xticks(list(range(1, 10)))
    ax.set_xticklabels([f"{h:02d}" for h in range(1, 10)])
    ax.set_xlabel(f"Hour (UTC), {plot_mwr.UTC_DATE_LABEL}")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              fontsize=9.0, handlelength=3.0, labelspacing=0.5)
    fig.tight_layout()
    return plot_mwr.save_figure(fig, Path(out_dir), stem)


def write_series_plots(tables: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    paths: list[Path] = []
    for var, prefix in SERIES_FILES:
        abs_label = f"{var} {INNER_RADIUS_KM:g} km ensemble-mean RMSE (K)"
        rel_label = (f"{var} ensemble-mean RMSE reduction vs "
                     f"{BASELINE_GROUP} (%)")
        paths.extend(plot_series(tables[var], "rmse_k", abs_label, out_dir,
                                 f"{prefix}_rmse_absolute"))
        paths.extend(plot_series(tables[var], "improvement_percent", rel_label,
                                 out_dir, f"{prefix}_rmse_relative", percent=True))
    return paths


def _copy_exact(src: Path, dst: Path) -> Path:
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"missing input file: {src}")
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
    return dst


def copy_fig3(ocean_dir: Path, out_dir: Path) -> list[Path]:
    return [_copy_exact(Path(ocean_dir) / name, Path(out_dir) / name)
            for name in FIG3_FILES]


def write_mwr_figures(csv_lookup: dict, cache: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    old_vars = plot_mwr.VARIABLES
    paths: list[Path] = []
    try:
        plot_mwr.VARIABLES = TABLE_VARIABLES
        fig1_df = plot_mwr.compute_fig1_table(csv_lookup)
        fig2_values, fig2_df = plot_mwr.compute_fig2(cache)
        fig4_reduction, fig4_counts = plot_mwr.compute_fig4(cache)

        fig1_csv = out_dir / "fig1_contributions.csv"
        fig1_df.to_csv(fig1_csv, index=False)
        paths.append(fig1_csv)
        fig2_csv = out_dir / "fig2_radius_time.csv"
        fig2_df.to_csv(fig2_csv, index=False)
        paths.append(fig2_csv)
        paths.extend(plot_mwr.write_fig4_tables(fig4_reduction, fig4_counts, out_dir))

        plot_mwr.VARIABLES = DISPLAY_VARIABLES
        rename = dict(zip(TABLE_VARIABLES, DISPLAY_VARIABLES))
        fig1_plot_df = fig1_df.copy()
        fig1_plot_df["variable"] = fig1_plot_df["variable"].map(rename)
        paths.extend(plot_mwr.plot_fig1(fig1_plot_df, out_dir))
        paths.extend(plot_mwr.plot_fig2(fig2_values, out_dir))
        paths.extend(plot_mwr.plot_fig4(fig4_reduction, out_dir))
    finally:
        plot_mwr.VARIABLES = old_vars
    return paths


def run(ocean_dir: Path, out_dir: Path) -> list[Path]:
    ocean_dir = Path(ocean_dir)
    out_dir = Path(out_dir)
    if ocean_dir.resolve() == out_dir.resolve():
        raise ValueError("--out-dir must be separate from --ocean-dir")
    for name in FIG3_FILES:
        src = ocean_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing Fig3 file: {src}")

    old_tables = {
        table_var: load_old_table(ocean_dir / plot_mwr.CSV_NAMES[file_var])
        for table_var, file_var in zip(TABLE_VARIABLES, OLD_FILE_VARIABLES)
    }
    fig3_df = load_fig3_ensemble(ocean_dir / "fig3_ensemble.csv")
    lookups = fig3_lookups(fig3_df)
    cache = load_ensmean_cache(out_dir / "cache")
    tables = {
        var: build_timeseries_table(old_tables[var], lookups[var], var)
        for var in TABLE_VARIABLES
    }
    csv_lookup = csv_lookup_from_tables(tables)
    cross_check_ensmean(csv_lookup, cache)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for var, prefix in SERIES_FILES:
        csv_path = out_dir / f"{prefix}_rmse_timeseries.csv"
        tables[var].to_csv(csv_path, index=False)
        paths.append(csv_path)
    paths.extend(write_series_plots(tables, out_dir))
    paths.extend(copy_fig3(ocean_dir, out_dir))
    paths.extend(write_mwr_figures(csv_lookup, cache, out_dir))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocean-dir", type=Path, required=True,
                        help="Existing prior mwr_ocean.py output directory")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Directory with extraction cache/ (0030.npz ... 0900.npz); "
                             "figures and tables are written here")
    args = parser.parse_args(argv)
    if args.ocean_dir.resolve() == args.out_dir.resolve():
        parser.error("--out-dir must be separate from --ocean-dir")
    for path in run(args.ocean_dir, args.out_dir):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
