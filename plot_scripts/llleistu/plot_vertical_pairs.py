#!/usr/bin/env python3
"""Paired SC/WC, EAKF/QCF_RHF vertical profiles -> vertical_pairs.csv and Fig. 10."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMMON = ("time cycle lead stage region coupling filter level npoints n_members "
          "ens_mean rmse").split()
VAR_ORDER = ("T_phys", "QVAPOR", "OM_TMP")
COMBOS = {("SC", "EAKF"), ("SC", "QCF_RHF"), ("WC", "EAKF"), ("WC", "QCF_RHF")}
LEADS = {0, 0.5, 1, 1.5, 2, 2.5, 3}
TIME_CENTERS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
TIME_EDGES = np.linspace(-0.25, 3.25, 8)  # explicit cell edges about the common centers
REGION = "coldwake_40_150_east"
SCALE = {"T_phys": 1e3, "QVAPOR": 1e6, "OM_TMP": 1e3}
UNITS = {"T_phys": "mK", "QVAPOR": "mg kg⁻¹", "OM_TMP": "mK"}
ROWLAB = {"T_phys": "T (mK)", "QVAPOR": "q (mg kg⁻¹)", "OM_TMP": "OM_TMP (mK)"}
KEY = ["time", "cycle", "lead", "region", "variable", "level"]
OUTCOLS = KEY + ["height_m", "depth_m", "pblh_mean", "om_ml_mean", "sc_pblh_mean",
                 "sc_om_ml_mean", "sc_pblh_mean_eakf", "sc_pblh_mean_qcf_rhf",
                 "sc_om_ml_mean_eakf", "sc_om_ml_mean_qcf_rhf",
                 "npoints", "n_members", "response_eakf",
                 "response_qcf_rhf", "response_qcf_minus_eakf", "rmse_gain_eakf",
                 "rmse_gain_qcf_rhf", "rmse_gain_qcf_minus_eakf",
                 "rmse_eakf_minus_qcf_rhf_sc", "rmse_eakf_minus_qcf_rhf_wc"]
COLS = {"response": ("response_eakf", "response_qcf_rhf", "response_qcf_minus_eakf"),
        "skill": ("rmse_gain_eakf", "rmse_gain_qcf_rhf", "rmse_gain_qcf_minus_eakf")}
TITLES = {"response": ("EAKF\nSC − WC (means)", "QCF_RHF\nSC − WC (means)", "QCF_RHF − EAKF\n(interaction)"),
          "skill": ("EAKF\nWC − SC (RMSE)", "QCF_RHF\nWC − SC (RMSE)", "QCF_RHF − EAKF\n(interaction)")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "savefig.facecolor": "white"})

def _load(path, kind):
    df = pd.read_csv(path)
    req = COMMON + list(("variable", "height_m", "pblh_mean") if kind == "atm" else ("depth_m", "om_ml_mean"))
    miss = [c for c in req if c not in df.columns]
    if miss: raise ValueError(f"{path.name}: missing columns {miss}")
    df = df.copy()
    for c in ("time", "region", "coupling", "filter", "stage"): df[c] = df[c].astype(str).str.strip()
    if kind == "ocean":
        if "variable" in df and not (df["variable"].astype(str).str.strip() == "OM_TMP").all(): raise ValueError(f"{path.name}: ocean variable must be OM_TMP")
        df["variable"] = "OM_TMP"; df["height_m"] = np.nan; df["pblh_mean"] = np.nan
    else:
        df["variable"] = df["variable"].astype(str).str.strip()
        if not df["variable"].isin(("T_phys", "QVAPOR")).all(): raise ValueError(f"{path.name}: invalid atmosphere variable")
        df["depth_m"] = np.nan; df["om_ml_mean"] = np.nan
    nums = ("cycle", "lead", "level", "npoints", "n_members", "ens_mean", "rmse")
    for c in nums: df[c] = pd.to_numeric(df[c], errors="coerce")
    if any(df[c].isna().any() or not np.isfinite(df[c]).all() for c in nums): raise ValueError(f"{path.name}: invalid numeric values")
    if not df["cycle"].isin([0, 3, 6]).all(): raise ValueError("cycle must be 0/3/6")
    if not df["coupling"].isin(["SC", "WC"]).all() or not df["filter"].isin(["EAKF", "QCF_RHF"]).all(): raise ValueError("invalid coupling/filter")
    if (df["npoints"] <= 0).any() or (df["n_members"] <= 0).any(): raise ValueError("invalid supports")
    if (df["level"] < 0).any() or not np.allclose(df["level"], np.round(df["level"])): raise ValueError("level must be zero-based integer")
    if not df["lead"].isin(LEADS).all(): raise ValueError("invalid lead")
    st = df["stage"].map(lambda s: "analysis" if str(s).strip().lower().startswith("analysis") else "forecast" if str(s).strip().lower().startswith("forecast") else "")
    if not (((df["lead"] == 0) & (st == "analysis")) | ((df["lead"] > 0) & (st == "forecast"))).all(): raise ValueError("stage/lead mismatch")
    df["cycle"] = df["cycle"].astype(int); df["level"] = df["level"].astype(int)
    for c in ("npoints", "n_members"):
        if not np.allclose(df[c], np.round(df[c])): raise ValueError(f"non-integer {c}")
        df[c] = df[c].astype(int)
    coord = "height_m" if kind == "atm" else "depth_m"
    df[coord] = pd.to_numeric(df[coord], errors="coerce")
    if not np.isfinite(df[coord]).all(): raise ValueError(f"{path.name}: invalid {coord}")
    df["pblh_mean"] = pd.to_numeric(df["pblh_mean"], errors="coerce"); df["om_ml_mean"] = pd.to_numeric(df["om_ml_mean"], errors="coerce")
    if np.isinf(df[["pblh_mean", "om_ml_mean"]]).any().any(): raise ValueError(f"{path.name}: infinite auxiliary coordinate")
    if kind == "atm": df = df[df["lead"] > 0].copy()
    else: df.loc[df["lead"] == 0, "om_ml_mean"] = np.nan
    return df

def _pair(atm, ocean):
    df = pd.concat([atm, ocean], ignore_index=True)
    if df.duplicated(KEY + ["coupling", "filter"]).any(): raise ValueError("duplicate combinations")
    order = (("SC", "EAKF"), ("WC", "EAKF"), ("SC", "QCF_RHF"), ("WC", "QCF_RHF")); recs = []
    for k, s in df.groupby(KEY, sort=False, dropna=False):
        idx = s.set_index(["coupling", "filter"])
        if len(s) != 4 or set(idx.index) != COMBOS: raise ValueError(f"support combination/count mismatch: {k}")
        if s["npoints"].nunique() != 1 or s["n_members"].nunique() != 1: raise ValueError(f"support count mismatch: {k}")
        sc_e, wc_e, sc_q, wc_q = [float(idx.loc[p, "ens_mean"]) for p in order]
        rs_e, rw_e, rs_q, rw_q = [float(idx.loc[p, "rmse"]) for p in order]
        re, rq, ge, gq = sc_e - wc_e, sc_q - wc_q, rw_e - rs_e, rw_q - rs_q
        sc = s[s["coupling"] == "SC"]; rec = dict(zip(KEY, k))
        rec.update(height_m=float(s["height_m"].mean()), depth_m=float(s["depth_m"].mean()),
                   pblh_mean=float(s["pblh_mean"].mean()), om_ml_mean=float(s["om_ml_mean"].mean()),
                   sc_pblh_mean=float(sc["pblh_mean"].mean()), sc_om_ml_mean=float(sc["om_ml_mean"].mean()),
                   sc_pblh_mean_eakf=float(idx.loc[("SC", "EAKF"), "pblh_mean"]),
                   sc_pblh_mean_qcf_rhf=float(idx.loc[("SC", "QCF_RHF"), "pblh_mean"]),
                   sc_om_ml_mean_eakf=float(idx.loc[("SC", "EAKF"), "om_ml_mean"]),
                   sc_om_ml_mean_qcf_rhf=float(idx.loc[("SC", "QCF_RHF"), "om_ml_mean"]),
                   npoints=int(s["npoints"].iloc[0]), n_members=int(s["n_members"].iloc[0]),
                   response_eakf=re, response_qcf_rhf=rq, response_qcf_minus_eakf=rq - re,
                   rmse_gain_eakf=ge, rmse_gain_qcf_rhf=gq, rmse_gain_qcf_minus_eakf=gq - ge,
                   rmse_eakf_minus_qcf_rhf_sc=rs_e - rs_q, rmse_eakf_minus_qcf_rhf_wc=rw_e - rw_q)
        recs.append(rec)
    out = pd.DataFrame.from_records(recs)
    if out.empty: raise ValueError("no paired profiles after stale exclusion")
    vo = {v: i for i, v in enumerate(VAR_ORDER)}; out["_v"] = out["variable"].map(vo)
    return out.sort_values(["region", "cycle", "_v", "lead", "level", "time"]).drop(columns="_v")[OUTCOLS].reset_index(drop=True)

def load_and_pair(interface_dir):
    d = Path(interface_dir)
    return _pair(_load(d / "vertical_atm_profiles.csv", "atm"), _load(d / "vertical_ocean_profiles.csv", "ocean"))

def _symlim(a):
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    m = float(np.max(np.abs(a))) if a.size else 0.0
    return m if m > 0 else 1.0

def _midpoint_edges(centers):
    c = np.asarray(centers, dtype=float)
    if c.ndim != 1 or c.size < 2: raise ValueError("vertical coordinate needs at least two levels")
    if not np.all(np.isfinite(c)) or not np.all(np.diff(c) > 0): raise ValueError("vertical coordinate must be finite and strictly increasing")
    mid = 0.5 * (c[1:] + c[:-1]); e = np.empty(c.size + 1)
    e[1:-1] = mid; e[0] = 2.0 * c[0] - mid[0]; e[-1] = 2.0 * c[-1] - mid[-1]
    return e

def _grid(sub, col, coord):
    levels = np.sort(sub["level"].unique()).astype(int)
    g = sub.groupby(["level", "lead"])[[col, coord]].mean()
    c = g[col].unstack("lead").reindex(index=levels, columns=TIME_CENTERS)
    y = g[coord].unstack("lead").reindex(index=levels, columns=TIME_CENTERS)
    cv = c.to_numpy(float); yv = y.to_numpy(float)
    if (sub["lead"] == 0).any():
        if np.isnan(cv).any() or np.isnan(yv).any(): raise ValueError("incomplete regional lead-level grid for plotting")
    else:
        # Atmosphere has no analysis lead (lead 0 stays blank); all forecast leads must be complete.
        if np.isnan(cv[:, 1:]).any() or np.isnan(yv[:, 1:]).any(): raise ValueError("incomplete regional lead-level grid for plotting")
        if not np.isnan(cv[:, 0]).all(): raise ValueError("unexpected analysis lead in atmosphere grid")
    ym = y.mean(axis=1, skipna=True).to_numpy(float)  # 1D mean vertical coordinate per level over leads
    ye = _midpoint_edges(ym)
    if coord == "height_m":
        ye[0] = max(0.0, ye[0])  # clamp atmospheric bottom edge to 0
        if not np.all(np.diff(ye) > 0): raise ValueError("non-monotonic height edges")
    return TIME_CENTERS, TIME_EDGES, ye, cv

def _render(d, out_dir, kind, stem):
    cols = COLS[kind]; fig = plt.figure(figsize=(11.0, 8.8))
    left, right, bottom, top = 0.085, 0.955, 0.082, 0.885
    gp, gc, gb, cw, vgap = 0.032, 0.007, 0.060, 0.011, 0.080
    w = (right - left - gp - gb - 2 * gc - 2 * cw) / 3; h = (top - bottom - 2 * vgap) / 3
    x0 = left; x1 = x0 + w + gp; c1 = x1 + w + gc; x2 = c1 + cw + gb; c2 = x2 + w + gc
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="lightgray")
    for r, var in enumerate(VAR_ORDER):
        sub = d[d["variable"] == var]
        if sub.empty: raise ValueError(f"missing plot variable {var}")
        coord = "depth_m" if var == "OM_TMP" else "height_m"; scale = SCALE[var]
        grids = [_grid(sub, col, coord) for col in cols]; arrs = [g[3] * scale for g in grids]
        lim12 = _symlim(np.concatenate([arrs[0].ravel(), arrs[1].ravel()])); lim3 = _symlim(arrs[2].ravel())
        y = top - (r + 1) * h - r * vgap
        aux = ("sc_om_ml_mean_eakf", "sc_om_ml_mean_qcf_rhf") if var == "OM_TMP" else ("sc_pblh_mean_eakf", "sc_pblh_mean_qcf_rhf")
        lines = [sub[sub["lead"] >= 0.5].groupby("lead")[a].mean().dropna() for a in aux]
        for ci, xpos in enumerate((x0, x1, x2)):
            ax = fig.add_axes([xpos, y, w, h]); leads, xe, ye, _ = grids[ci]; lim = lim3 if ci == 2 else lim12
            mesh = ax.pcolormesh(xe, ye, arrs[ci], shading="flat", cmap=cmap, vmin=-lim, vmax=lim, rasterized=False)
            if ci == 0: m12 = mesh
            if ci == 2: m3 = mesh
            ax.set_xlim(xe[0], xe[-1]); ax.set_xticks(leads); ax.set_xticklabels([f"{v:g}" for v in leads])
            ax.tick_params(labelsize=7, length=2.5, width=0.5, pad=2); ax.yaxis.set_major_locator(plt.MaxNLocator(5))
            for sp in ax.spines.values(): sp.set_linewidth(0.6)
            if var == "OM_TMP": ax.invert_yaxis()
            if ci == 0: ax.set_ylabel("Depth (m)" if var == "OM_TMP" else "Height (m)", fontsize=8, labelpad=2)
            if r == 2: ax.set_xlabel("Lead (h)", fontsize=8, labelpad=2)
            ax.text(-0.015, 1.02, "abcdefghi"[3 * r + ci], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
            if ci < 2 and len(lines[ci]):
                ax.plot(lines[ci].index.to_numpy(float), lines[ci].to_numpy(float), color="k", lw=1.0, ls="--", dashes=(3.2, 1.8))
        for cpos, mesh, lim in ((c1, m12, lim12), (c2, m3, lim3)):
            cb = fig.colorbar(mesh, cax=fig.add_axes([cpos, y, cw, h])); cb.set_ticks([-lim, 0.0, lim])
            cb.set_ticklabels([f"{-lim:.3g}", "0", f"{lim:.3g}"]); cb.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=1.5)
            cb.outline.set_linewidth(0.5)
        if r == 0:
            for ci, cx in enumerate((x0 + w / 2, x1 + w / 2, x2 + w / 2)):
                fig.text(cx, top + 0.038, TITLES[kind][ci], ha="center", va="bottom", fontsize=8.5, linespacing=1.15)
        fig.text(0.016, y + h / 2, ROWLAB[var], rotation=90, va="center", ha="center", fontsize=8.5)
    for ext in ("png", "pdf"): fig.savefig(Path(out_dir) / f"{stem}.{ext}", dpi=200)
    plt.close(fig)

def plot_figures(pairs, out_dir, region=REGION, cycle=0):
    d = pairs[(pairs["region"] == region) & (pairs["cycle"] == cycle)]
    if d.empty: raise ValueError(f"No pairs for {region}, cycle {cycle}")
    missing = [v for v in VAR_ORDER if v not in set(d["variable"])]
    if missing: raise ValueError(f"Missing plot variables {missing}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for kind, stem in (("response", "fig10_paired_response"), ("skill", "fig10_paired_skill")): _render(d, out, kind, stem)
    return d

def build(interface_dir, out_dir):
    pairs = load_and_pair(interface_dir); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "vertical_pairs.csv", index=False); plot_figures(pairs, out)
    return pairs

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interface", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv); build(a.interface, a.out)

if __name__ == "__main__": main()
