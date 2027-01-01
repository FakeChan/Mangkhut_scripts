"""Probit-scaled ensemble-mean shift scaling diagnostic."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

HOURS = (0, 3, 6)
CSV_FIELDS = [
    "cycle", "N", "Lmin", "Lmax", "Lmean",
    "r_skew_vs_std_shift", "r_skew_vs_std_shift_over_sqrtL_minus_1",
    "r_skew_vs_std_shift_over_L_minus_1",
]
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
})


def _finite_1d(name, values, n):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"{name} shape {arr.shape} does not match {n} cells")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def load_cycle(out, h):
    path = Path(out) / f"probit_skew_h{h:02d}.npz"
    with np.load(path, allow_pickle=False) as z:
        mask = np.asarray(z["valid_mask"])
        raw = z["skew"], z["std_shift"], z["pre_q"]
    if mask.ndim != 2 or mask.dtype.kind != "b":
        raise ValueError("valid_mask must be a 2-D boolean array")
    n = int(np.count_nonzero(mask))
    if n == 0:
        raise ValueError("valid_mask contains no valid cells")
    return (mask, _finite_1d("skew", raw[0], n),
            _finite_1d("std_shift", raw[1], n),
            _finite_1d("pre_q", raw[2], n))


def load_L(root, h, valid_mask, pre_q, pathway, audit=None):
    """Production-only loader for local inflation factor L and pre_q alignment."""
    if audit is None:
        import pathway_audit as a
    else:
        a = audit
    root = Path(root)
    p = Path(pathway) / f"fig6_{h:02d}.npz"
    s = a.reconstruct_geometry(root, h, a.load_fig6(p), p)["slice"]
    work = (root / "oceanAssim1Run1" / "QCF_RHF" / "dart" /
            f"10_{h:02d}_00" / "ocean" / "work")
    L = np.asarray(a.read_om_tmp_surface(
        work / "preassim_priorinf_mean_d02.nc")[s][valid_mask], dtype=float)
    pre = np.asarray(a.read_om_tmp_surface(
        work / "preassim_mean_d02.nc")[s][valid_mask], dtype=float)
    n = int(np.count_nonzero(valid_mask))
    pq = np.asarray(pre_q, dtype=float)
    if L.ndim != 1 or L.shape[0] != n or pre.ndim != 1 or pre.shape[0] != n:
        raise ValueError("L or preassim field shape does not match valid_mask")
    if pq.ndim != 1 or pq.shape[0] != n:
        raise ValueError("pre_q shape does not match valid_mask")
    if not (np.all(np.isfinite(L)) and np.all(np.isfinite(pre)) and
            np.all(np.isfinite(pq))):
        raise ValueError("L, preassim mean, or pre_q contains non-finite values")
    if not np.allclose(pre, pq, rtol=0.0, atol=1e-6):
        raise ValueError("preassim mean is not aligned with pre_q")
    if np.any(L <= 1.0):
        raise ValueError("local variance factor L must be > 1")
    return L


def _corr(a, b):
    if a.size < 2:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    den = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
    return float(np.dot(da, db) / den) if den > 0 else float("nan")


def scaling_stats(skew, std_shift, L):
    skew = np.asarray(skew, dtype=float)
    if skew.ndim != 1 or skew.size == 0:
        raise ValueError("skew must be a non-empty 1-D array")
    n = skew.size
    skew = _finite_1d("skew", skew, n)
    std_shift = _finite_1d("std_shift", std_shift, n)
    L = _finite_1d("L", L, n)
    if np.any(L <= 1.0):
        raise ValueError("local variance factor L must be > 1")
    ys = std_shift / (np.sqrt(L) - 1.0)
    yl = std_shift / (L - 1.0)
    return {
        "N": n, "Lmin": float(L.min()), "Lmax": float(L.max()),
        "Lmean": float(L.mean()), "r_std_shift": _corr(skew, std_shift),
        "r_sqrtL": _corr(skew, ys), "r_L": _corr(skew, yl),
        "y_sqrtL": ys, "y_L": yl,
    }


def write_scaling_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _limits(values):
    v = np.asarray(values, dtype=float)
    lo, hi = float(np.min(v)), float(np.max(v))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError("plot limits require finite values")
    span = hi - lo
    pad = 0.05 * span if span > 0 else max(0.5, 0.1 * max(abs(lo), 1.0))
    if span > 0:
        pad = max(pad, 1e-6 * max(abs(lo), abs(hi), 1.0))
    return lo - pad, hi + pad


def binned_median(x, y, nbins=12):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size == 0:
        return np.array([]), np.array([])
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, nbins + 1)))
    if edges.size < 2:
        return np.array([np.median(x)]), np.array([np.median(y)])
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)
    bx, by = [], []
    for j in range(edges.size - 1):
        m = idx == j
        if np.any(m):
            bx.append(np.median(x[m]))
            by.append(np.median(y[m]))
    return np.asarray(bx), np.asarray(by)


def render_scaling(panels, out):
    out = Path(out)
    xlim = _limits(np.concatenate([p["x"] for p in panels]))
    ylim = _limits(np.concatenate([p["y"] for p in panels]))
    extent = (xlim[0], xlim[1], ylim[0], ylim[1])
    fig, axes = plt.subplots(1, len(panels), figsize=(10.8, 3.4), sharex=True,
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    cmap, hexes = plt.get_cmap("viridis"), []
    for ax, p in zip(axes, panels):
        hb = ax.hexbin(p["x"], p["y"], gridsize=36, extent=extent, mincnt=1,
                       linewidths=0.15, cmap=cmap,
                       norm=LogNorm(vmin=1.0, vmax=2.0))
        hexes.append(hb)
        ax.axhline(0.0, color="0.55", lw=0.7, ls="--", zorder=1)
        ax.axvline(0.0, color="0.55", lw=0.7, ls="--", zorder=1)
        bx, by = binned_median(p["x"], p["y"])
        if bx.size:
            ax.plot(bx, by, color="#d62728", lw=1.8, marker="o", ms=3.0,
                    mec="white", mew=0.4, zorder=5)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(direction="out", length=3, width=0.6)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        ax.text(0.03, 0.97, f"{p['h']:02d} UTC\n$r = {p['r']:.3f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
                linespacing=1.2, zorder=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75",
                          lw=0.4, alpha=0.85))
    max_count = 1.0
    for hb in hexes:
        arr = hb.get_array()
        if arr is not None:
            vals = np.ma.compressed(arr) if np.ma.isMaskedArray(arr) else np.asarray(arr)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                max_count = max(max_count, float(np.max(vals)))
    norm = LogNorm(vmin=1.0, vmax=max(1.5, max_count))
    for hb in hexes:
        hb.set_cmap(cmap)
        hb.set_norm(norm)
        hb.changed()
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=axes.tolist(), shrink=0.88, pad=0.02,
                        aspect=18, label="Hexbin count (log scale)")
    cbar.ax.tick_params(labelsize=8)
    axes[0].set_ylabel(r"$\Delta\mu / [\sigma(\sqrt{\lambda}-1)]$", labelpad=6)
    axes[len(axes) // 2].set_xlabel("Skewness", labelpad=4)
    png, pdf = out / "fig_probit_scaled.png", out / "fig_probit_scaled.pdf"
    fig.savefig(png, dpi=200, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return png, pdf


def run(root, out, pathway):
    root, out, pathway = Path(root), Path(out), Path(pathway)
    out.mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    for h in HOURS:
        mask, skew, std_shift, pre_q = load_cycle(out, h)
        L = load_L(root, h, mask, pre_q, pathway)
        st = scaling_stats(skew, std_shift, L)
        rows.append({
            "cycle": h, "N": st["N"], "Lmin": st["Lmin"], "Lmax": st["Lmax"],
            "Lmean": st["Lmean"], "r_skew_vs_std_shift": st["r_std_shift"],
            "r_skew_vs_std_shift_over_sqrtL_minus_1": st["r_sqrtL"],
            "r_skew_vs_std_shift_over_L_minus_1": st["r_L"],
        })
        panels.append({"h": h, "x": skew, "y": st["y_sqrtL"], "r": st["r_sqrtL"]})
    write_scaling_csv(out / "scaling.csv", rows)
    render_scaling(panels, out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pathway", type=Path, default=None)
    args = ap.parse_args(argv)
    pathway = args.pathway if args.pathway is not None else args.root / "pathway"
    run(args.root, args.out, pathway)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
