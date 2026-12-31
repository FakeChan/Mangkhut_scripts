#!/usr/bin/env python3
"""Plot interface figures (Fig. 8-10) from CSV files in --out-dir."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

CYCLES = (0, 3, 6)
CYCLE_TITLES = {0: "00 UTC", 3: "03 UTC", 6: "06 UTC"}
COUPLINGS, FILTERS = ("WC", "SC"), ("EAKF", "QCF_RHF")
COLORS = {"WC": "#D55E00", "SC": "#009E73"}
LINESTYLES = {"EAKF": "-", "QCF_RHF": (0, (5, 2))}
MARKERS = {"EAKF": "o", "QCF_RHF": "s"}
REGION_ALL, REGION_COLDWAKE = "all_0_150", "coldwake_40_150_east"
STRING_COLUMNS = {"stage", "region", "coupling", "filter", "variable", "flux_var",
                  "contrast", "time"}
FIG9_REGIONS = (("inner_0_40", "0–40 km Inner Core"),
                ("outer_40_150", "40–150 km Outer Core"),
                ("coldwake_40_150_east", "40–150 km East Cold Wake"))
DIVERGING_CMAP = plt.get_cmap("RdBu").copy(); DIVERGING_CMAP.set_bad("#E6E6E6")


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(lambda s: pd.to_numeric(s, errors="coerce")
                    if s.name not in STRING_COLUMNS and s.dtype == object else s)


def _prefer_forecast(df: pd.DataFrame) -> pd.DataFrame:
    if "stage" not in df.columns or "lead" not in df.columns:
        return df.copy()
    stage = df["stage"].astype(str).str.strip().str.lower()
    lead = pd.to_numeric(df["lead"], errors="coerce")
    keep = ((stage.eq("analysis") & np.isclose(lead, 0.0))
            | (stage.eq("forecast") & (lead > 0.0)))
    return df[keep].copy() if keep.any() else df.copy()


def _mean(series) -> float:
    if series is None or len(series) == 0:
        return np.nan
    vals = pd.to_numeric(series, errors="coerce").to_numpy(float)
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else np.nan


def _annotate(ax, x, y, text, ha="left", fontsize=7.3) -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="bottom",
            fontsize=fontsize, bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                         edgecolor="0.7", alpha=0.88))


def _save(fig, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def _group_curve(df, cycle, coupling, filt, col):
    q = df[np.isclose(df["cycle"], cycle) & df["coupling"].eq(coupling)
           & df["filter"].eq(filt)]
    if q.empty: return np.array([]), np.array([])
    g = q.groupby("lead", as_index=False)[col].mean().sort_values("lead")
    return g["lead"].to_numpy(float), g[col].to_numpy(float)


def _sc_adv_curve(df, cycle, col):
    base = np.isclose(df["cycle"], cycle) & df["coupling"].eq("SC")
    e = df[base & df["filter"].eq("EAKF")]
    q = df[base & df["filter"].eq("QCF_RHF")]
    if e.empty or q.empty: return np.array([]), np.array([])
    e, q = e.groupby("lead")[col].mean(), q.groupby("lead")[col].mean()
    idx = e.index.intersection(q.index).sort_values()
    return idx.to_numpy(float), 1000.0 * (e.loc[idx].to_numpy(float)
                                           - q.loc[idx].to_numpy(float))


def _load_probit_audit(path: Path):
    """Return {'QCF_RHF': share_pct, 'EAKF': share_pct} for 00 UTC 0-150 km."""
    if not path.is_file(): return {}
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError):
        return {}
    needed = {"filter", "mean_mse_gain_raw_to_pre", "mean_mse_gain_total"}
    if not needed.issubset(df.columns): return {}
    q = df.copy()
    q["_filter"] = (q["filter"].astype(str).str.strip().str.upper()
                    .str.replace("-", "_", regex=False))
    for col in ("cycle", "time", "valid_time"):
        if col in q.columns:
            vals = q[col].astype(str).str.strip().str.lower()
            is_zero = (np.isclose(pd.to_numeric(vals, errors="coerce"), 0)
                       | vals.str.fullmatch(r"0+\s*(utc|z)?"))
            if not is_zero.any(): return {}
            q = q[is_zero]
            break
    for col in ("region", "domain", "area"):
        if col in q.columns:
            vals = (q[col].astype(str).str.lower().str.replace(" ", "", regex=False)
                    .str.replace("_", "-", regex=False))
            mask = vals.str.fullmatch(r"(?:all-)?0-150(?:-?km)?")
            if not mask.any(): return {}
            q = q[mask]
            break
    out, gains = {}, {}
    for name in ("QCF_RHF", "EAKF"):
        rows = q[q["_filter"].str.contains("QCF") if name == "QCF_RHF"
                 else q["_filter"].eq("EAKF")]
        raw = _mean(rows["mean_mse_gain_raw_to_pre"])
        total = _mean(rows["mean_mse_gain_total"])
        if rows.empty or not np.isfinite(raw) or not np.isfinite(total): continue
        gains[name] = (raw, total)
        if not np.isclose(total, 0.0):
            out[name] = 100.0 * raw / total
    if "QCF_RHF" in gains and "EAKF" in gains:
        raw_qcf, tot_qcf = gains["QCF_RHF"]
        raw_eakf, tot_eakf = gains["EAKF"]
        if not np.isclose(tot_qcf - tot_eakf, 0.0):
            out["gap_share"] = (100.0 * (raw_qcf - raw_eakf)
                                / (tot_qcf - tot_eakf))
    return out


def plot_fig8(bias_df: pd.DataFrame, out_dir: Path, pathway_dir=None) -> None:
    df = _prefer_forecast(_coerce_numeric(bias_df))
    df = df[df["region"].eq(REGION_ALL) & df["variable"].eq("OM_TMP")]
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 8.7))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.125,
                        hspace=0.38, wspace=0.18)
    group_handles = [
        Line2D([0], [0], color=COLORS[c], linestyle=LINESTYLES[f],
               marker=MARKERS[f], markersize=4, lw=1.6, label=f"{c} · {f}")
        for c in COUPLINGS for f in FILTERS]
    row_names, row_cols = ("Mean bias (K)", "Centered RMSE (K)"), ("bias", "std")
    specs = (("mse", "black", "-", "Total ΔMSE"),
             ("std_sq", "#009E73", (0, (5, 2)), "Spatial pattern ΔStd²"),
             ("bias_sq", "#D55E00", ":", "Mean bias ΔBias²"))
    for j, cycle in enumerate(CYCLES):
        for row in (0, 1):
            ax = axes[row, j]
            for coupling in COUPLINGS:
                for filt in FILTERS:
                    x, y = _group_curve(df, cycle, coupling, filt, row_cols[row])
                    if x.size:
                        ax.plot(x, y, color=COLORS[coupling],
                                linestyle=LINESTYLES[filt], marker=MARKERS[filt],
                                markersize=3.5, lw=1.5)
            if row == 0:
                ax.axhline(0.0, color="0.45", lw=0.9, ls="--", zorder=0)
            ax.set_title(f"({chr(97 + row * 3 + j)}) {CYCLE_TITLES[cycle]}",
                         loc="left", fontsize=10)
            ax.set_xlim(-0.05, 3.05)
            if j == 0:
                ax.set_ylabel(row_names[row])
            if row == 1:
                ax.set_xlabel("Lead time (h)")
        ax = axes[2, j]
        for col, color, ls, _ in specs:
            x, y = _sc_adv_curve(df, cycle, col)
            if x.size:
                ax.plot(x, y, color=color, linestyle=ls, lw=1.7)
        ax.axhline(0.0, color="0.45", lw=0.9, ls="--", zorder=0)
        ax.set_title(f"({chr(103 + j)}) {CYCLE_TITLES[cycle]}",
                     loc="left", fontsize=10)
        ax.set_xlim(-0.05, 3.05)
        ax.set_xlabel("Lead time (h)")
        if j == 0:
            ax.set_ylabel("SC MSE advantage\n(10$^{-3}$ K$^2$; + = QCF better)")
    if pathway_dir is not None:
        audit = _load_probit_audit(Path(pathway_dir) / "fig6_stage_audit.csv")
        lines = ["00 UTC raw→pre probit:"]
        if "gap_share" in audit:
            lines.append(f"QCF gap share: {audit['gap_share']:.1f}%")
        if "QCF_RHF" in audit:
            lines.append(f"(QCF own: {audit['QCF_RHF']:.1f}%)")
        if len(lines) > 1:
            _annotate(axes[2, 0], 0.02, 0.04, "\n".join(lines), fontsize=7.2)
    adv_handles = [Line2D([0], [0], color=color, linestyle=ls, lw=1.7, label=label)
                   for _, color, ls, label in specs]
    fig.legend(handles=group_handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.965), ncol=4, frameon=False, fontsize=9)
    fig.legend(handles=adv_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.012), ncol=3, frameon=False, fontsize=9)
    _save(fig, out_dir, "fig8_bias_std")


def _flux_curve(df, region, flux_var, contrast) -> pd.DataFrame:
    q = df[df["region"].eq(region) & df["flux_var"].eq(flux_var)
           & df["contrast"].eq(contrast)]
    if q.empty: return pd.DataFrame()
    return (q.groupby("hour_utc", as_index=False).mean(numeric_only=True)
            .sort_values("hour_utc"))


def plot_fig9(flux_df: pd.DataFrame, out_dir: Path) -> None:
    df = _coerce_numeric(flux_df).copy()
    df["hour_utc"] = df["cycle"] + df["lead"]
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.8))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.08,
                        hspace=0.58, wspace=0.21)
    qcf_style = dict(color=COLORS["SC"], linestyle=LINESTYLES["QCF_RHF"],
                     marker=MARKERS["QCF_RHF"], markersize=3.8, lw=1.6)
    eakf_style = dict(color=COLORS["SC"], linestyle=LINESTYLES["EAKF"],
                      marker=MARKERS["EAKF"], markersize=3.8, lw=1.6)
    for j, (region, title) in enumerate(FIG9_REGIONS):
        ax = axes[0, j]
        qcf = _flux_curve(df, region, "HFX", "ERR_SC_QCF")
        eakf = _flux_curve(df, region, "HFX", "ERR_SC_EAKF")
        if not qcf.empty:
            ax.plot(qcf["hour_utc"], qcf["actual_rmse"], **qcf_style)
            ax.plot(qcf["hour_utc"], qcf["dyn_rms"], color="#0072B2", lw=1.25)
            ax.plot(qcf["hour_utc"], qcf["thermo_rms"], color="#D55E00", lw=1.25)
        if not eakf.empty:
            ax.plot(eakf["hour_utc"], eakf["actual_rmse"], **eakf_style)
        dyn_mse, thermo_mse = _mean(qcf.get("dyn_mse")), _mean(qcf.get("thermo_mse"))
        share = (100.0 * dyn_mse / (dyn_mse + thermo_mse)
                 if np.isfinite(dyn_mse) and np.isfinite(thermo_mse)
                 and dyn_mse + thermo_mse != 0 else np.nan)
        corr = _mean(qcf.get("proxy_corr"))
        lines = ["QCF_RHF mean",
                 f"dyn MSE share {share:.0f}%" if np.isfinite(share)
                 else "dyn MSE share n/a",
                 f"proxy r {corr:.2f}" if np.isfinite(corr) else "proxy r n/a"]
        _annotate(ax, 0.02, 0.04, "\n".join(lines), fontsize=7.4)
        ax.set_title(f"({chr(97 + j)}) {title}", loc="left", fontsize=10)
        ax.set_xlim(0.5, 9.0)
        for cycle_h in (3.0, 6.0):
            ax.axvline(cycle_h, color="0.55", ls="--", lw=0.85, zorder=0)
        if j == 0:
            ax.set_ylabel("HFX RMS (W m$^{-2}$)")
        ax = axes[1, j]
        diff = _flux_curve(df, region, "HFX", "QCF_minus_EAKF_SC")
        if not diff.empty:
            ax.plot(diff["hour_utc"], -diff["dyn_mse_diff"], color="#0072B2",
                    marker="o", markersize=3.2, lw=1.7)
            ax.plot(diff["hour_utc"], -diff["thermo_mse_diff"], color="#009E73",
                    marker="^", markersize=3.4, lw=1.7)
            ax.plot(diff["hour_utc"], -diff["proxy_mse_diff"], color="black",
                    marker="D", markersize=3.0, lw=1.8)
        ax.axhline(0.0, color="0.45", ls="--", lw=0.85, zorder=0)
        lines = ["SC−WC (QCF_RHF) mean RMS"]
        for flux_var in ("HFX", "LH"):
            rows = _flux_curve(df, region, flux_var, "SC_minus_WC_QCF")
            thermo, dyn = _mean(rows.get("thermo_rms")), _mean(rows.get("dyn_rms"))
            lines.append(f"{flux_var}: thermo {thermo:.1f} | dyn {dyn:.1f}"
                         if np.isfinite(thermo) and np.isfinite(dyn)
                         else f"{flux_var}: n/a")
        _annotate(ax, 0.98, 0.04, "\n".join(lines), ha="right")
        ax.set_title(f"({chr(100 + j)}) {title}", loc="left", fontsize=10)
        ax.set_xlabel("Forecast hour (UTC)")
        ax.set_xlim(0.5, 9.0)
        for cycle_h in (3.0, 6.0):
            ax.axvline(cycle_h, color="0.55", ls="--", lw=0.85, zorder=0)
        if j == 0:
            ax.set_ylabel("MSE reduction (W$^2$ m$^{-4}$)")
    row1_handles = [
        Line2D([0], [0], label="SC QCF_RHF actual", **qcf_style),
        Line2D([0], [0], label="SC EAKF actual", **eakf_style),
        Line2D([0], [0], color="#0072B2", lw=1.3, label="QCF_RHF dyn-wind RMS"),
        Line2D([0], [0], color="#D55E00", lw=1.3, label="QCF_RHF thermo-ΔT RMS")]
    row2_handles = [
        Line2D([0], [0], color="#0072B2", marker="o", markersize=3.4, lw=1.7,
               label="−dyn_mse_diff (wind)"),
        Line2D([0], [0], color="#009E73", marker="^", markersize=3.6, lw=1.7,
               label="−thermo_mse_diff (ΔT)"),
        Line2D([0], [0], color="black", marker="D", markersize=3.2, lw=1.8,
               label="−proxy_mse_diff (total)")]
    fig.legend(handles=row1_handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=False, fontsize=8.8)
    fig.legend(handles=row2_handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.505), ncol=3, frameon=False, fontsize=8.8)
    _save(fig, out_dir, "fig9_flux_decomp")


def _profile_pivot(df, coupling, filt, value_col, cycle=None):
    q = df[df["coupling"].eq(coupling) & df["filter"].eq(filt)]
    if cycle is not None:
        q = q[np.isclose(q["cycle"], cycle)]
    if q.empty or "level" not in q.columns: return None
    g = q.groupby(["lead", "level"], as_index=False)[value_col].mean()
    leads, levels = np.sort(g["lead"].unique()), np.sort(g["level"].unique())
    mat = (g.pivot(index="level", columns="lead", values=value_col)
           .reindex(index=levels, columns=leads))
    return mat, leads, levels


def _level_coords(df, y_col):
    if "level" not in df.columns or y_col not in df.columns: return None
    return df.groupby("level")[y_col].mean()


def _with_level_coords(field, level_y):
    if field is None or level_y is None: return field
    arr, leads, levels = field
    return arr, leads, level_y.reindex(levels).to_numpy(float)


def _difference(reference, positive, negative):
    if reference is None: return None
    mat, leads, levels = reference
    def aligned(profile):
        if profile is None: return np.full(mat.shape, np.nan)
        return profile[0].reindex(index=levels, columns=leads).to_numpy(float)
    return aligned(positive) - aligned(negative), leads, levels


def _boundary_line(df, coupling, filt, boundary_col, cycle=None):
    q = df[df["coupling"].eq(coupling) & df["filter"].eq(filt)]
    if cycle is not None:
        q = q[np.isclose(q["cycle"], cycle)]
    if q.empty or boundary_col not in q.columns: return np.array([]), np.array([])
    g = q.groupby("lead")[boundary_col].mean().sort_index()
    return g.index.to_numpy(float), g.to_numpy(float)


def _symmetric_max(fields) -> float:
    vmax = 0.0
    for field in fields:
        if field is not None:
            vals = np.asarray(field, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                vmax = max(vmax, float(np.max(np.abs(vals))))
    return vmax if vmax > 0 else 1.0


def _contour_if_variable(ax, x, y, z) -> None:
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
        return
    finite = z[np.isfinite(z)]
    if finite.size < 4:
        return
    lo, hi = float(finite.min()), float(finite.max())
    if not np.isfinite(hi - lo) or np.isclose(hi, lo, rtol=1e-6, atol=1e-10):
        return
    cs = ax.contour(x, y, z, levels=np.linspace(lo, hi, 5),
                    colors="0.15", linewidths=0.65, alpha=0.7)
    if cs is not None and len(getattr(cs, "levels", ())):
        try:
            ax.clabel(cs, fmt="%.3f", fontsize=6.5)
        except (ValueError, TypeError, RuntimeError):
            pass


def _draw_profile_panel(ax, field, boundary, vmax, title, y_label,
                        lim, invert=False, contour=None):
    if field is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title(title, loc="left", fontsize=8.8)
        return None
    arr, leads, levels = field
    im = ax.pcolormesh(leads, levels, arr, shading="auto",
                       cmap=DIVERGING_CMAP, vmin=-vmax, vmax=vmax)
    if contour is not None:
        _contour_if_variable(ax, contour[1], contour[2], contour[0])
    if boundary is not None and len(boundary[0]):
        ax.plot(boundary[0], boundary[1], color="0.12", ls="--", lw=1.25)
    ax.set_title(title, loc="left", fontsize=8.8)
    ax.set_ylabel(y_label)
    ax.set_xlim(0.0, 3.0)
    ax.set_xticks([0.0, 1.0, 2.0, 3.0])
    if invert:
        ax.set_ylim(lim[1], lim[0])
        ax.set_yticks([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    else:
        ax.set_ylim(lim[0], lim[1])
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    return im


def plot_fig10(atm_df: pd.DataFrame, ocean_df: pd.DataFrame, out_dir: Path) -> None:
    atm = _prefer_forecast(_coerce_numeric(atm_df)).copy()
    atm["height_km"] = atm["height_m"] / 1000.0
    atm["pblh_km"] = atm["pblh_mean"] / 1000.0
    ocean = _prefer_forecast(_coerce_numeric(ocean_df))
    specs = (
        (atm, "T_phys", "height_km", "pblh_km", (0.0, 2.2), False,
         "Atmosphere height (km)"),
        (ocean, "OM_TMP", "depth_m", "om_ml_mean", (5.0, 60.0), True,
         "Ocean depth (m)"))
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 8.8), layout="constrained")
    for row, (source, variable, y_col, b_col, lim, invert, ylabel) in enumerate(specs):
        df = source[source["region"].eq(REGION_COLDWAKE)]
        if "variable" in source.columns:
            df = df[df["variable"].eq(variable)]
        df = df[(df["lead"] >= 0.0) & (df["lead"] <= 3.0)
                & (df[y_col] >= lim[0]) & (df[y_col] <= lim[1])]
        level_y = _level_coords(df, y_col)
        sc0 = _profile_pivot(df, "SC", "QCF_RHF", "rmse", cycle=0)
        wc0 = _profile_pivot(df, "WC", "QCF_RHF", "rmse", cycle=0)
        sc = _profile_pivot(df, "SC", "QCF_RHF", "rmse")
        wc = _profile_pivot(df, "WC", "QCF_RHF", "rmse")
        eakf = _profile_pivot(df, "SC", "EAKF", "rmse")
        fields = [_with_level_coords(_difference(sc0, wc0, sc0), level_y),
                  _with_level_coords(_difference(sc, wc, sc), level_y),
                  _with_level_coords(_difference(sc, eakf, sc), level_y)]
        b0 = _boundary_line(df, "SC", "QCF_RHF", b_col, cycle=0)
        bmean = _boundary_line(df, "SC", "QCF_RHF", b_col)
        boundaries = (b0, bmean, bmean)
        sc_ens = _profile_pivot(df, "SC", "QCF_RHF", "ens_mean", cycle=0)
        wc_ens = _profile_pivot(df, "WC", "QCF_RHF", "ens_mean", cycle=0)
        contours = (_with_level_coords(
            _difference(sc_ens, sc_ens, wc_ens), level_y), None, None)
        vmax_sc_wc = _symmetric_max([fields[0][0] if fields[0] is not None else None,
                                     fields[1][0] if fields[1] is not None else None])
        vmax_filt = _symmetric_max([fields[2][0] if fields[2] is not None else None])
        bname = "PBLH" if row == 0 else "ML depth"
        first = 97 if row == 0 else 100
        sc_wc_ims, filt_im = [], None
        for j in range(3):
            if j == 0:
                label, note = f"00 UTC {variable}: SC vs WC (QCF_RHF)", f"dashed {bname}; contours SC−WC mean"
            elif j == 1:
                label, note = f"3-cycle {variable}: SC vs WC (QCF_RHF)", f"dashed {bname}"
            else:
                label, note = f"3-cycle {variable}: SC filter gain", f"dashed {bname} (EAKF − QCF_RHF)"
            title = f"({chr(first + j)}) {label}\n{note}"
            vmax = vmax_filt if j == 2 else vmax_sc_wc
            im = _draw_profile_panel(axes[row, j], fields[j], boundaries[j], vmax,
                                     title, ylabel if j == 0 else "", lim,
                                     invert=invert, contour=contours[j])
            if im is not None:
                if j == 2:
                    filt_im = im
                else:
                    sc_wc_ims.append(im)
            if row == 1:
                axes[row, j].set_xlabel("Lead time (h)")
        if sc_wc_ims:
            fig.colorbar(sc_wc_ims[-1], ax=list(axes[row, :2]), shrink=0.9, pad=0.015,
                         label="SC vs WC: RMSE reduction (K; blue = better)")
        if filt_im is not None:
            fig.colorbar(filt_im, ax=axes[row, 2], shrink=0.9, pad=0.015,
                         label="SC filter gain: RMSE reduction (K; blue = better)")
    _save(fig, out_dir, "fig10_vertical_propagation")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pathway-dir")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pathway_dir = Path(args.pathway_dir) if args.pathway_dir else None
    plot_fig8(pd.read_csv(out_dir / "bias_std_timeseries.csv"), out_dir, pathway_dir)
    plot_fig9(pd.read_csv(out_dir / "flux_decomp_timeseries.csv"), out_dir)
    plot_fig10(pd.read_csv(out_dir / "vertical_atm_profiles.csv"),
               pd.read_csv(out_dir / "vertical_ocean_profiles.csv"), out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
