#!/usr/bin/env python3
"""Paired SC/WC, EAKF/QCF_RHF vertical profiles and MWR Figure 10 panels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMMON = ("time cycle lead stage region coupling filter level npoints n_members "
          "ens_mean rmse").split()
ATM_VARS = ("T_phys", "QVAPOR")
VAR_ORDER = ("T_phys", "QVAPOR", "OM_TMP")
COMBOS = {("SC", "EAKF"), ("SC", "QCF_RHF"), ("WC", "EAKF"), ("WC", "QCF_RHF")}
LEADS = {0, 0.5, 1, 1.5, 2, 2.5, 3}
REGION = "coldwake_40_150_east"
SCALE = {"T_phys": 1e3, "QVAPOR": 1e6, "OM_TMP": 1e3}
UNITS = {"T_phys": "mK", "QVAPOR": "mg kg⁻¹", "OM_TMP": "mK"}
ROWLAB = {"T_phys": "T (mK)", "QVAPOR": "q (mg kg⁻¹)", "OM_TMP": "OM_TMP (mK)"}
KEY = ["time", "cycle", "lead", "region", "variable", "level"]
OUTCOLS = KEY + ["height_m", "depth_m", "pblh_mean", "om_ml_mean", "sc_pblh_mean",
                 "sc_om_ml_mean", "npoints", "n_members", "response_eakf",
                 "response_qcf_rhf", "response_qcf_minus_eakf", "rmse_gain_eakf",
                 "rmse_gain_qcf_rhf", "rmse_gain_qcf_minus_eakf",
                 "rmse_eakf_minus_qcf_rhf_sc", "rmse_eakf_minus_qcf_rhf_wc"]
COLS = {"response": ("response_eakf", "response_qcf_rhf", "response_qcf_minus_eakf"),
        "skill": ("rmse_gain_eakf", "rmse_gain_qcf_rhf", "rmse_gain_qcf_minus_eakf")}
TITLES = {"response": ("EAKF\nSC − WC (means)", "QCF_RHF\nSC − WC (means)",
                       "QCF_RHF − EAKF\n(interaction)"),
          "skill": ("EAKF\nWC − SC (RMSE)", "QCF_RHF\nWC − SC (RMSE)",
                    "QCF_RHF − EAKF\n(interaction)")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.linewidth": 0.6, "savefig.facecolor": "white"})

def _stage(s):
    s = str(s).strip().lower()
    if s.startswith("analysis"): return "analysis"
    if s.startswith("forecast"): return "forecast"
    raise ValueError(f"Invalid stage: {s!r}")

def _load(path, kind):
    df = pd.read_csv(path)
    req = COMMON + (["variable", "height_m", "pblh_mean"] if kind == "atm"
                    else ["depth_m", "om_ml_mean"])
    miss = [c for c in req if c not in df.columns]
    if miss: raise ValueError(f"{path.name}: missing columns {miss}")
    df = df.copy()
    for c in ("time", "region", "coupling", "filter", "stage"):
        df[c] = df[c].astype(str).str.strip()
    if kind == "ocean":
        if "variable" in df:
            df["variable"] = df["variable"].astype(str).str.strip()
            if not (df["variable"] == "OM_TMP").all():
                raise ValueError(f"{path.name}: ocean variable must be OM_TMP")
        df["variable"] = "OM_TMP"; df["height_m"] = np.nan; df["pblh_mean"] = np.nan
    else:
        df["variable"] = df["variable"].astype(str).str.strip()
        if not df["variable"].isin(ATM_VARS).all():
            raise ValueError(f"{path.name}: invalid atmosphere variable")
        df["depth_m"] = np.nan; df["om_ml_mean"] = np.nan
    for c in ("cycle", "lead", "level", "npoints", "n_members", "ens_mean", "rmse"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[c].isna().any() or not np.isfinite(df[c]).all():
            raise ValueError(f"{path.name}: invalid numeric {c}")
    if not df["cycle"].isin([0, 3, 6]).all(): raise ValueError("cycle must be 0/3/6")
    if not df["coupling"].isin(["SC", "WC"]).all() or not df["filter"].isin(["EAKF", "QCF_RHF"]).all():
        raise ValueError("invalid coupling/filter")
    if (df["npoints"] <= 0).any() or (df["n_members"] <= 0).any():
        raise ValueError("invalid supports")
    if (df["level"] < 0).any() or not np.allclose(df["level"], np.round(df["level"])):
        raise ValueError("level must be zero-based integer")
    if not df["lead"].isin(LEADS).all(): raise ValueError("invalid lead")
    st = df["stage"].map(_stage)
    if not (((df["lead"] == 0) & (st == "analysis")) | ((df["lead"] > 0) & (st == "forecast"))).all():
        raise ValueError("stage/lead mismatch")
    df["cycle"] = df["cycle"].astype(int); df["level"] = df["level"].astype(int)
    for c in ("npoints", "n_members"):
        if not np.allclose(df[c], np.round(df[c])): raise ValueError(f"non-integer {c}")
        df[c] = df[c].astype(int)
    coord = "height_m" if kind == "atm" else "depth_m"
    df[coord] = pd.to_numeric(df[coord], errors="coerce")
    if not np.isfinite(df[coord]).all(): raise ValueError(f"{path.name}: invalid {coord}")
    for c in ("pblh_mean", "om_ml_mean"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if np.isinf(df[c]).any(): raise ValueError(f"{path.name}: infinite {c}")
    if kind == "atm":
        df = df[df["lead"] > 0].copy()
    else:
        df.loc[df["lead"] == 0, "om_ml_mean"] = np.nan
    return df

def _pair(atm, ocean):
    df = pd.concat([atm, ocean], ignore_index=True)
    if df.duplicated(KEY + ["coupling", "filter"]).any(): raise ValueError("duplicate combinations")
    recs = []
    for k, s in df.groupby(KEY, sort=False, dropna=False):
        idx = s.set_index(["coupling", "filter"])
        if len(s) != 4 or set(idx.index) != COMBOS:
            raise ValueError(f"support combination/count mismatch: {k}")
        if s["npoints"].nunique() != 1 or s["n_members"].nunique() != 1:
            raise ValueError(f"support count mismatch: {k}")
        order = (("SC", "EAKF"), ("WC", "EAKF"), ("SC", "QCF_RHF"), ("WC", "QCF_RHF"))
        sc_e, wc_e, sc_q, wc_q = [float(idx.loc[p, "ens_mean"]) for p in order]
        rs_e, rw_e, rs_q, rw_q = [float(idx.loc[p, "rmse"]) for p in order]
        re, rq = sc_e - wc_e, sc_q - wc_q
        ge, gq = rw_e - rs_e, rw_q - rs_q
        sc = s[s["coupling"] == "SC"]
        rec = dict(zip(KEY, k))
        rec.update(height_m=float(s["height_m"].mean()), depth_m=float(s["depth_m"].mean()),
                   pblh_mean=float(s["pblh_mean"].mean()), om_ml_mean=float(s["om_ml_mean"].mean()),
                   sc_pblh_mean=float(sc["pblh_mean"].mean()), sc_om_ml_mean=float(sc["om_ml_mean"].mean()),
                   npoints=int(s["npoints"].iloc[0]), n_members=int(s["n_members"].iloc[0]),
                   response_eakf=re, response_qcf_rhf=rq, response_qcf_minus_eakf=rq - re,
                   rmse_gain_eakf=ge, rmse_gain_qcf_rhf=gq, rmse_gain_qcf_minus_eakf=gq - ge,
                   rmse_eakf_minus_qcf_rhf_sc=rs_e - rs_q, rmse_eakf_minus_qcf_rhf_wc=rw_e - rw_q)
        recs.append(rec)
    out = pd.DataFrame.from_records(recs)
    if out.empty: raise ValueError("no paired profiles after stale exclusion")
    vo = {v: i for i, v in enumerate(VAR_ORDER)}
    out["_v"] = out["variable"].map(vo)
    return out.sort_values(["region", "cycle", "_v", "lead", "level", "time"]).drop(columns="_v")[OUTCOLS].reset_index(drop=True)

def load_and_pair(interface_dir):
    d = Path(interface_dir)
    return _pair(_load(d / "vertical_atm_profiles.csv", "atm"),
                 _load(d / "vertical_ocean_profiles.csv", "ocean"))

def _symlim(a):
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    m = float(np.max(np.abs(a))) if a.size else 0.0
    return m if m > 0 else 1.0

def _grid(sub, col, coord):
    leads = np.sort(sub["lead"].unique()).astype(float)
    levels = np.sort(sub["level"].unique()).astype(int)
    g = sub.groupby(["level", "lead"])[[col, coord]].mean()
    c = g[col].unstack("lead").reindex(index=levels, columns=leads)
    y = g[coord].unstack("lead").reindex(index=levels, columns=leads)
    if c.isna().any().any() or y.isna().any().any():
        raise ValueError("incomplete regional lead-level grid for plotting")
    return leads, np.tile(leads, (len(levels), 1)), y.to_numpy(float), c.to_numpy(float)

def _render(d, out_dir, kind, stem):
    cols = COLS[kind]
    fig = plt.figure(figsize=(11.0, 8.8))
    left, right, bottom, top = 0.085, 0.955, 0.082, 0.885
    gp, gc, gb, cw, vgap = 0.032, 0.007, 0.060, 0.011, 0.080
    w = (right - left - gp - gb - 2 * gc - 2 * cw) / 3
    h = (top - bottom - 2 * vgap) / 3
    x0 = left; x1 = x0 + w + gp; c1 = x1 + w + gc
    x2 = c1 + cw + gb; c2 = x2 + w + gc
    for r, var in enumerate(VAR_ORDER):
        sub = d[d["variable"] == var]
        if sub.empty: raise ValueError(f"missing plot variable {var}")
        coord = "depth_m" if var == "OM_TMP" else "height_m"
        scale = SCALE[var]
        grids = [_grid(sub, col, coord) for col in cols]
        arrs = [g[3] * scale for g in grids]
        lim12 = _symlim(np.concatenate([arrs[0].ravel(), arrs[1].ravel()]))
        lim3 = _symlim(arrs[2].ravel())
        y = top - (r + 1) * h - r * vgap
        aux = "sc_om_ml_mean" if var == "OM_TMP" else "sc_pblh_mean"
        line = sub[sub["lead"] >= 0.5].groupby("lead")[aux].mean().dropna()
        for ci, xpos in enumerate((x0, x1, x2)):
            ax = fig.add_axes([xpos, y, w, h])
            leads, x, yy, _ = grids[ci]
            lim = lim3 if ci == 2 else lim12
            mesh = ax.pcolormesh(x, yy, arrs[ci], shading="nearest", cmap="RdBu_r",
                                 vmin=-lim, vmax=lim, rasterized=False)
            if ci == 0: m12 = mesh
            if ci == 2: m3 = mesh
            ax.set_xticks(leads); ax.set_xticklabels([f"{v:g}" for v in leads])
            ax.tick_params(labelsize=7, length=2.5, width=0.5, pad=2)
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
            for sp in ax.spines.values(): sp.set_linewidth(0.6)
            if var == "OM_TMP": ax.invert_yaxis()
            if ci == 0:
                ax.set_ylabel("Depth (m)" if var == "OM_TMP" else "Height (m)", fontsize=8, labelpad=2)
            if r == 2: ax.set_xlabel("Lead (h)", fontsize=8, labelpad=2)
            ax.text(-0.015, 1.02, "abcdefghi"[3 * r + ci], transform=ax.transAxes,
                    fontsize=9, fontweight="bold", ha="right", va="bottom")
            if ci < 2 and len(line):
                ax.plot(line.index.to_numpy(float), line.to_numpy(float), color="k",
                        lw=1.0, ls="--", dashes=(3.2, 1.8))
        for cpos, mesh, lim in ((c1, m12, lim12), (c2, m3, lim3)):
            cb = fig.colorbar(mesh, cax=fig.add_axes([cpos, y, cw, h]))
            cb.set_ticks([-lim, 0.0, lim])
            cb.set_ticklabels([f"{-lim:.3g}", "0", f"{lim:.3g}"])
            cb.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=1.5)
            cb.outline.set_linewidth(0.5)
            cb.set_label(UNITS[var], fontsize=7, labelpad=2)
        if r == 0:
            for ci, cx in enumerate((x0 + w / 2, x1 + w / 2, x2 + w / 2)):
                fig.text(cx, top + 0.038, TITLES[kind][ci], ha="center", va="bottom",
                         fontsize=8.5, linespacing=1.15)
        fig.text(0.016, y + h / 2, ROWLAB[var], rotation=90, va="center", ha="center", fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(Path(out_dir) / f"{stem}.{ext}", dpi=200)
    plt.close(fig)

def plot_figures(pairs, out_dir, region=REGION, cycle=0):
    d = pairs[(pairs["region"] == region) & (pairs["cycle"] == cycle)]
    if d.empty: raise ValueError(f"No pairs for {region}, cycle {cycle}")
    missing = [v for v in VAR_ORDER if v not in set(d["variable"])]
    if missing: raise ValueError(f"Missing plot variables {missing}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for kind, stem in (("response", "fig10_paired_response"), ("skill", "fig10_paired_skill")):
        _render(d, out, kind, stem)
    return d

def build(interface_dir, out_dir):
    pairs = load_and_pair(interface_dir)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "vertical_pairs.csv", index=False)
    plot_figures(pairs, out)
    return pairs

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interface", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    build(a.interface, a.out)

if __name__ == "__main__":
    main()
