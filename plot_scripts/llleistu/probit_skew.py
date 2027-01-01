"""Raw QCF_RHF ocean-temperature member skew versus pre-minus-raw mean shifts.

The adjacent ``pathway_audit`` module is imported locally only inside the data
loader; all statistics, caching, tables and plotting are independently testable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

CYCLES = (0, 3, 6)
FILTERS = ("EAKF", "QCF_RHF")
DATE = "2018-09-10"
TOL_K = 5e-6
DIST_KM = 150.0
SKEW_BINS = ("<-1", "-1:-0.5", "-0.5:0", ">=0")
SKEW_CUTS = np.array([-1.0, -0.5, 0.0])
CACHE_VERSION = 1
SUMMARY_FILE = "summary.csv"
BINS_FILE = "bins.csv"
FIGURE_STEM = "fig_probit_skew"
CYCLE_STEM = "probit_skew"
SUMMARY_COLUMNS = [
    "h", "N", "mean_skew", "mean_delta_K", "fraction_negative",
    "mean_eakf_delta_K", "delta_mse", "mse_raw", "mse_pre",
    "r_skew_shift", "r_skew_std_shift", "n_zero_spread", "n_nonfinite",
    "n_mask",
]
BIN_COLUMNS = [
    "h", "bin", "N", "median_skew", "mean", "median", "q25", "q75",
    "mean_std", "median_std", "q25_std", "q75_std",
]
NPZ_FIELDS = (
    "skew", "delta_K", "std_shift", "sigma_K", "raw_q", "pre_q",
    "raw_eakf", "pre_eakf", "nr",
)


def _as_float(a):
    if np.ma.isMaskedArray(a):
        return np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)
    return np.asarray(a, dtype=np.float64)


def _mean(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()) if x.size else float("nan")


def pearson(x, y):
    """Finite-sample Pearson r; NaN if fewer than two points or no variance."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError("pearson arrays must have the same shape")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        return float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt(np.dot(xc, xc) * np.dot(yc, yc))
    if not np.isfinite(den) or den <= 0.0:
        return float("nan")
    return float(np.dot(xc, yc) / den)


def member_moments(members):
    """Population mean, sigma (ddof=0), and m3/sigma**3 along leading axis.

    A cell with zero (or non-finite) spread gets NaN skew and is excluded later.
    """
    mean = m2 = m3 = None
    n = 0
    for raw in members:
        x = _as_float(raw)
        if n == 0:
            mean = np.zeros_like(x, dtype=np.float64)
            m2 = np.zeros_like(x, dtype=np.float64)
            m3 = np.zeros_like(x, dtype=np.float64)
        elif x.shape != mean.shape:
            raise ValueError("all members must have the same shape")
        n += 1
        delta = x - mean
        dn = delta / n
        term1 = delta * dn * (n - 1)
        m3 = m3 + term1 * dn * (n - 2) - 3.0 * dn * m2
        m2 = m2 + term1
        mean = mean + dn
    if n == 0:
        raise ValueError("at least one member is required")
    sigma = np.sqrt(np.maximum(m2 / n, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = np.where(sigma > 0.0, (m3 / n) / sigma**3, np.nan)
    ok = np.isfinite(mean) & np.isfinite(sigma) & (sigma > 0.0)
    return mean, sigma, np.where(ok, skew, np.nan)


def read_om_tmp(path, ys, xs):
    """Read OM_TMP[0, 0, ys, xs] as real float64, with masked values as NaN."""
    import netCDF4

    with netCDF4.Dataset(os.fspath(path)) as ds:
        arr = ds.variables["OM_TMP"][0, 0, ys, xs]
        if np.iscomplexobj(arr):
            raise ValueError(f"OM_TMP must be real: {path}")
        if np.ma.isMaskedArray(arr):
            out = np.ma.filled(arr.astype(np.float64), np.nan)
        else:
            out = np.asarray(arr, dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def member_paths(root, h):
    """Return the 50 QCF_RHF prior member paths for cycle h (0, 3, 6)."""
    h = int(h)
    root = Path(root)
    if h == 0:
        d = root / "oceanAssim0Run1" / "QCF_RHF" / "analysis" / "10_00_00"
        return [d / f"analysis_d02.mem{i:03d}" for i in range(1, 51)]
    if h in (3, 6):
        d = root / "oceanAssim1Run1" / "QCF_RHF" / "wrfout" / f"10_{h - 3:02d}_00"
        name = f"wrfout_d02_{DATE}_{h:02d}:00:00"
        return [d / f"{i:03d}" / name for i in range(1, 51)]
    raise ValueError(f"unsupported cycle h={h}; expected one of {CYCLES}")


def moments_over_files(paths, ys, xs, reader=None):
    reader = read_om_tmp if reader is None else reader
    return member_moments(reader(p, ys, xs) for p in paths)


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def _slice_meta(s):
    if isinstance(s, slice):
        return [_py(s.start), _py(s.stop), _py(s.step)]
    return np.asarray(s).tolist()


def _array_sha1(a):
    h = hashlib.sha1()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def geometry_metadata(geom, ys=None, xs=None):
    """JSON-safe geometry fingerprint used to invalidate cached moments."""
    if ys is None or xs is None:
        ys, xs = geom["slice"]
    meta = {"ys": _slice_meta(ys), "xs": _slice_meta(xs), "fields": {}}
    for k in sorted(geom, key=str):
        if k == "slice":
            continue
        v = geom[k]
        if isinstance(v, np.ndarray):
            meta["fields"][str(k)] = {
                "shape": list(v.shape), "dtype": str(v.dtype),
                "sha1": _array_sha1(v),
            }
        else:
            try:
                json.dumps(v)
                meta["fields"][str(k)] = v
            except (TypeError, ValueError):
                meta["fields"][str(k)] = repr(v)
    return meta


def _source_meta(paths):
    pstr, sizes, mtimes = [], [], []
    for p in map(Path, paths):
        st = p.stat()
        pstr.append(str(p.resolve()))
        sizes.append(int(st.st_size))
        mtimes.append(int(st.st_mtime_ns))
    return pstr, sizes, mtimes


def _cache_meta(paths, geom, ys, xs):
    pstr, sizes, mtimes = _source_meta(paths)
    gmeta = json.dumps(
        geometry_metadata(geom, ys, xs), sort_keys=True, separators=(",", ":")
    )
    return {"paths": pstr, "sizes": sizes, "mtimes": mtimes, "geom": gmeta}


def _atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".npz", dir=os.fspath(path.parent)
    )
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_cache(path, meta):
    if not Path(path).is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if int(np.asarray(z["version"]).item()) != CACHE_VERSION:
                return None
            if str(np.asarray(z["geom"]).item()) != meta["geom"]:
                return None
            if not np.array_equal(
                np.asarray(z["paths"]).astype(str),
                np.asarray(meta["paths"], dtype=str),
            ):
                return None
            if not np.array_equal(
                np.asarray(z["sizes"], dtype=np.int64),
                np.asarray(meta["sizes"], dtype=np.int64),
            ):
                return None
            if not np.array_equal(
                np.asarray(z["mtimes"], dtype=np.int64),
                np.asarray(meta["mtimes"], dtype=np.int64),
            ):
                return None
            return {
                "mean": np.array(z["mean"], dtype=np.float64),
                "sigma": np.array(z["sigma"], dtype=np.float64),
                "skew": np.array(z["skew"], dtype=np.float64),
                "n_members": int(np.asarray(z["n_members"]).item()),
            }
    except Exception:
        return None


def cached_member_moments(paths, ys, xs, geom, cache_path, refresh=False, reader=None):
    """Load or compute member moments, caching compressed NPZ keyed by metadata."""
    paths = [Path(p) for p in paths]
    meta = _cache_meta(paths, geom, ys, xs)
    if not refresh:
        got = _load_cache(cache_path, meta)
        if got is not None:
            got["cache_hit"] = True
            return got
    mean, sigma, skew = moments_over_files(paths, ys, xs, reader=reader)
    n = len(paths)
    _atomic_savez(
        cache_path,
        version=np.int64(CACHE_VERSION),
        paths=np.asarray(meta["paths"], dtype=str),
        sizes=np.asarray(meta["sizes"], dtype=np.int64),
        mtimes=np.asarray(meta["mtimes"], dtype=np.int64),
        geom=np.asarray(meta["geom"], dtype=str),
        mean=np.asarray(mean, dtype=np.float64),
        sigma=np.asarray(sigma, dtype=np.float64),
        skew=np.asarray(skew, dtype=np.float64),
        n_members=np.int64(n),
    )
    return {"mean": mean, "sigma": sigma, "skew": skew,
            "n_members": n, "cache_hit": False}


def validate_raw_mean(member_mean, prior_q, mask, tol=TOL_K):
    """Abort when mask-point member mean differs from fig prior beyond tol K."""
    a = _as_float(member_mean)
    b = _as_float(prior_q)
    m = np.asarray(mask, dtype=bool)
    if a.shape != b.shape or a.shape != m.shape:
        raise ValueError(
            f"shape mismatch: member mean {a.shape}, fig prior {b.shape}, mask {m.shape}"
        )
    av, bv = a[m], b[m]
    if not (np.isfinite(av).all() and np.isfinite(bv).all()):
        raise ValueError("non-finite Q member mean or fig prior on mask")
    max_diff = float(np.max(np.abs(av - bv))) if av.size else 0.0
    if max_diff > tol:
        raise ValueError(
            f"Q member mean differs from fig prior on mask by {max_diff:.3e} K > {tol:.1e} K"
        )
    return max_diff


def _dart_pre(dart, name, idx):
    entry = None
    if name in dart:
        entry = dart[name]
    elif idx in dart:
        entry = dart[idx]
    else:
        for k, v in dart.items():
            if isinstance(k, str) and k.upper() == name.upper():
                entry = v
                break
    if entry is None:
        raise KeyError(f"missing DART filter {name!r}")
    return _as_float(entry["pre"])


def load_cycle_inputs(root, pathway, h, out, refresh=False):
    """Data function: local pathway_audit import, netCDF members, cache, validation."""
    import pathway_audit  # local import only in this data-loading function

    h = int(h)
    root, pathway, out = Path(root), Path(pathway), Path(out)
    fig = pathway_audit.load_fig6(pathway / f"fig6_{h:02d}.npz")
    geom = pathway_audit.reconstruct_geometry(root, h, fig, pathway / f"fig6_{h:02d}.npz")
    ys, xs = geom["slice"]
    dart = pathway_audit.load_dart_crops(root, h, geom)
    mask = np.asarray(pathway_audit.all_field_mask(fig, dart), dtype=bool) & (
        geom["dist"][ys, xs] <= DIST_KM
    )
    paths = member_paths(root, h)
    cache_path = out / "cache" / f"moments_h{h:02d}.npz"
    mom = cached_member_moments(paths, ys, xs, geom, cache_path, refresh=refresh)
    mean, sigma, skew = mom["mean"], mom["sigma"], mom["skew"]
    prior_q = _as_float(fig["prior"][1])
    validate_raw_mean(mean, prior_q, mask)
    if not (mean.shape == sigma.shape == skew.shape == mask.shape):
        raise ValueError(
            f"member moments/mask shapes differ for h={h}: "
            f"{mean.shape}, {sigma.shape}, {skew.shape}, {mask.shape}"
        )
    return {
        "h": h, "raw_q": mean, "pre_q": _dart_pre(dart, "QCF_RHF", 1),
        "sigma": sigma, "skew": skew,
        "raw_eakf": _as_float(fig["prior"][0]),
        "pre_eakf": _dart_pre(dart, "EAKF", 0),
        "nr": _as_float(fig["nr"]),
        "mask": mask, "paths": paths, "geom": geom,
        "cache_hit": bool(mom.get("cache_hit", False)),
    }


def analyze_cycle(h, raw_q, pre_q, sigma, skew, raw_eakf, pre_eakf, nr, mask):
    """Compute masked cycle statistics on one common, complete-case sample."""
    raw_q, pre_q, sigma, skew, raw_eakf, pre_eakf, nr = (
        _as_float(v) for v in (raw_q, pre_q, sigma, skew, raw_eakf, pre_eakf, nr)
    )
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2D")
    for name, a in (("raw_q", raw_q), ("pre_q", pre_q), ("sigma", sigma),
                    ("skew", skew), ("raw_eakf", raw_eakf),
                    ("pre_eakf", pre_eakf), ("nr", nr)):
        if a.shape != mask.shape:
            raise ValueError(f"{name} shape {a.shape} != mask shape {mask.shape}")
    delta = pre_q - raw_q
    with np.errstate(divide="ignore", invalid="ignore"):
        std_shift = np.where((sigma > 0.0) & np.isfinite(sigma), delta / sigma, np.nan)
    finite_sigma = np.isfinite(sigma)
    zero = (
        mask & finite_sigma & (sigma == 0.0)
        & np.isfinite(raw_q) & np.isfinite(pre_q) & np.isfinite(delta)
    )
    valid = (
        mask & np.isfinite(raw_q) & np.isfinite(pre_q)
        & finite_sigma & (sigma > 0.0) & np.isfinite(skew)
        & np.isfinite(delta) & np.isfinite(std_shift)
        & np.isfinite(raw_eakf) & np.isfinite(pre_eakf) & np.isfinite(nr)
    )
    zero &= ~valid
    n_bad = int(mask.sum()) - int(valid.sum()) - int(zero.sum())
    v = valid
    skew_v, delta_v, std_v = skew[v], delta[v], std_shift[v]
    eakf_delta = (pre_eakf - raw_eakf)[v]
    mse_raw = _mean((raw_q[v] - nr[v]) ** 2)
    mse_pre = _mean((pre_q[v] - nr[v]) ** 2)
    return {
        "h": int(h), "N": int(skew_v.size),
        "mean_skew": _mean(skew_v),
        "mean_delta_K": _mean(delta_v),
        "fraction_negative": float(np.mean(delta_v < 0.0)) if delta_v.size else float("nan"),
        "mean_eakf_delta_K": _mean(eakf_delta),
        "delta_mse": mse_pre - mse_raw, "mse_raw": mse_raw, "mse_pre": mse_pre,
        "r_skew_shift": pearson(skew_v, delta_v),
        "r_skew_std_shift": pearson(skew_v, std_v),
        "n_zero_spread": int(zero.sum()), "n_nonfinite": int(n_bad),
        "n_mask": int(mask.sum()),
        "skew": skew_v, "delta_K": delta_v, "std_shift": std_v,
        "sigma_K": sigma[v], "raw_q": raw_q[v], "pre_q": pre_q[v],
        "raw_eakf": raw_eakf[v], "pre_eakf": pre_eakf[v], "nr": nr[v],
        "delta_field": delta, "std_shift_field": std_shift,
        "mask": mask.copy(), "valid_mask": valid.copy(),
    }


def summary_row(result):
    return {k: result.get(k, np.nan) for k in SUMMARY_COLUMNS}


def summary_dataframe(results):
    return pd.DataFrame([summary_row(r) for r in results], columns=SUMMARY_COLUMNS)


def _qstats(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"mean": float("nan"), "median": float("nan"),
                "q25": float("nan"), "q75": float("nan")}
    q25, q75 = np.percentile(x, [25.0, 75.0])
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "q25": float(q25), "q75": float(q75)}


def summarize_bins(skew, delta_K, std_shift, h=None):
    """Mean, median and quartiles of shift and normalized shift by skew bin."""
    skew = np.asarray(skew, dtype=np.float64).ravel()
    delta_K = np.asarray(delta_K, dtype=np.float64).ravel()
    std_shift = np.asarray(std_shift, dtype=np.float64).ravel()
    if not (skew.shape == delta_K.shape == std_shift.shape):
        raise ValueError("skew, delta_K and std_shift must have equal length")
    ok = np.isfinite(skew) & np.isfinite(delta_K) & np.isfinite(std_shift)
    skew, delta_K, std_shift = skew[ok], delta_K[ok], std_shift[ok]
    which = np.digitize(skew, SKEW_CUTS)
    rows = []
    for i, label in enumerate(SKEW_BINS):
        sel = which == i
        ds, ss = _qstats(delta_K[sel]), _qstats(std_shift[sel])
        rows.append({
            "h": h, "bin": label, "N": int(sel.sum()),
            "median_skew": float(np.median(skew[sel])) if sel.any() else float("nan"),
            "mean": ds["mean"], "median": ds["median"], "q25": ds["q25"], "q75": ds["q75"],
            "mean_std": ss["mean"], "median_std": ss["median"],
            "q25_std": ss["q25"], "q75_std": ss["q75"],
        })
    return pd.DataFrame(rows, columns=BIN_COLUMNS)


def bins_frame(result):
    return summarize_bins(result["skew"], result["delta_K"], result["std_shift"],
                          h=result["h"])


def save_cycle_npz(result, path):
    payload = {k: np.asarray(result[k], dtype=np.float64) for k in NPZ_FIELDS}
    payload.update({
        "h": np.int64(result["h"]), "N": np.int64(result["N"]),
        "mask": np.asarray(result["mask"], dtype=bool),
        "valid_mask": np.asarray(result["valid_mask"], dtype=bool),
    })
    _atomic_savez(path, **payload)


def _finite_concat(arrays):
    out = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float64).ravel()
        a = a[np.isfinite(a)]
        if a.size:
            out.append(a)
    return np.concatenate(out) if out else np.empty(0, dtype=np.float64)


def _padded_range(arrays):
    vals = _finite_concat(arrays)
    if vals.size == 0:
        return (-1.0, 1.0)
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    pad = 0.05 * span if span > 0.0 else max(0.05 * abs(lo), 0.5)
    return (lo - pad, hi + pad)


def _hex_max(coll):
    if coll is None:
        return 0
    arr = coll.get_array()
    if arr is None:
        return 0
    if np.ma.isMaskedArray(arr):
        arr = arr.compressed()
    else:
        arr = np.asarray(arr).ravel()
    arr = arr[np.isfinite(arr)]
    return int(arr.max()) if arr.size else 0


def _binned_median(ax, bins, ycol, scale):
    ok = (
        (bins["N"].to_numpy() > 0)
        & np.isfinite(bins["median_skew"].to_numpy())
        & np.isfinite(bins[ycol].to_numpy())
    )
    if not ok.any():
        return
    ax.plot(
        bins.loc[ok, "median_skew"].to_numpy(),
        bins.loc[ok, ycol].to_numpy() * scale,
        color="#d62728", marker="o", ms=4.5, lw=1.2, mec="white", mew=0.6,
        zorder=6, label="Binned median",
    )


def make_figure(results):
    """Build the 2 x 3 hexbin figure; return (fig, axis_ranges)."""
    results = list(results)
    ncols = max(len(results), 1)
    xlim = _padded_range([r["skew"] for r in results])
    y_shift = _padded_range([np.asarray(r["delta_K"], dtype=float) * 1000.0
                             for r in results])
    y_std = _padded_range([r["std_shift"] for r in results])
    ylims = (y_shift, y_std)
    ylabels = ("Mean Q shift, pre − raw (mK)",
               "Standardized shift, (pre − raw)/σ")

    fig, axes = plt.subplots(
        2, ncols, figsize=(4.25 * ncols + 0.7, 7.5),
        constrained_layout=True, squeeze=False,
    )
    cmap = plt.get_cmap("viridis")
    hexes = [[None] * ncols for _ in range(2)]
    for j, r in enumerate(results):
        h = int(r["h"]) if "h" in r else j
        skew = np.asarray(r["skew"], dtype=float).ravel()
        bins = summarize_bins(r["skew"], r["delta_K"], r["std_shift"], h=h)
        ys = (np.asarray(r["delta_K"], dtype=float).ravel() * 1000.0,
              np.asarray(r["std_shift"], dtype=float).ravel())
        for i in range(2):
            ax = axes[i, j]
            ok = np.isfinite(skew) & np.isfinite(ys[i])
            if ok.any():
                hexes[i][j] = ax.hexbin(
                    skew[ok], ys[i][ok], gridsize=34,
                    extent=(xlim[0], xlim[1], ylims[i][0], ylims[i][1]),
                    bins="log", mincnt=1, cmap=cmap, linewidths=0.0, zorder=2,
                )
            else:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                        ha="center", va="center", color="0.45", zorder=3)
            ax.axhline(0.0, color="0.2", lw=0.8, ls="--", zorder=4)
            ax.axvline(0.0, color="0.2", lw=0.8, ls="--", zorder=4)
            _binned_median(ax, bins, "median" if i == 0 else "median_std",
                           1000.0 if i == 0 else 1.0)
            rkey = "r_skew_shift" if i == 0 else "r_skew_std_shift"
            rval = r.get(rkey, pearson(skew[ok], ys[i][ok]))
            rtxt = f"r = {rval:.2f}" if np.isfinite(rval) else "r = n/a"
            n = int(r.get("N", ok.sum()))
            ax.text(
                0.03, 0.97, f"{rtxt}\nN = {n:,}", transform=ax.transAxes,
                ha="left", va="top", fontsize=8.5, zorder=10,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.65", alpha=0.88),
            )
            if i == 0:
                ax.set_title(f"h = {h}   ({DATE} {h:02d}:00 UTC)", fontsize=10.2, pad=6)
            else:
                ax.set_xlabel("Raw QCF_RHF prior skew (50 members)")
            if j == 0:
                ax.set_ylabel(ylabels[i])
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylims[i])
            ax.tick_params(length=3, width=0.7)

    vmax = max([2] + [_hex_max(c) for row in hexes for c in row])
    norm = LogNorm(vmin=1.0, vmax=float(vmax))
    for row in hexes:
        for coll in row:
            if coll is not None:
                coll.set_cmap(cmap)
                coll.set_norm(norm)
                coll.set_clim(1.0, float(vmax))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array(np.array([1.0, float(vmax)]))
    for i in range(2):
        cbar = fig.colorbar(
            sm, ax=list(axes[i, :]), location="right", shrink=0.92, pad=0.015,
            aspect=32, label="Count per hexagon (log scale)",
        )
        cbar.ax.tick_params(labelsize=7.5)

    for ax in axes.ravel():
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.88)
            break
    fig.suptitle(
        "QCF_RHF raw-member skew vs. pre − raw Q shift (2018-09-10)",
        fontsize=12.2, fontweight="bold",
    )
    fig.supxlabel(
        "Domain: within 150 km of NR center, available ocean grid.  "
        "Shift = pre − raw (DART preassim mean − raw 50-member mean).\n"
        "Associations are shown; no causal claim.",
        fontsize=8.8, linespacing=1.35,
    )
    ranges = {"x": xlim, "y_shift_mK": y_shift, "y_std_shift": y_std,
              "count_vmax": vmax}
    return fig, ranges


def plot_results(results, out, basename=FIGURE_STEM):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rc = {
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10.2, "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white",
    }
    with plt.rc_context(rc):
        fig, ranges = make_figure(results)
        fig.savefig(out / f"{basename}.pdf", format="pdf")
        fig.savefig(out / f"{basename}.png", format="png", dpi=200)
        plt.close(fig)
    return ranges


def write_outputs(results, out):
    """Write summary/bins CSVs, per-cycle masked NPZs and the PDF/PNG figure."""
    results = list(results)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = summary_dataframe(results)
    bins = (pd.concat([bins_frame(r) for r in results], ignore_index=True)
            if results else pd.DataFrame(columns=BIN_COLUMNS))
    summary.to_csv(out / SUMMARY_FILE, index=False)
    bins.to_csv(out / BINS_FILE, index=False)
    for r in results:
        save_cycle_npz(r, out / f"{CYCLE_STEM}_h{int(r['h']):02d}.npz")
    ranges = plot_results(results, out)
    return {"results": results, "summary": summary, "bins": bins, "ranges": ranges}


def run(root, pathway, out, refresh=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for h in CYCLES:
        d = load_cycle_inputs(root, pathway, h, out, refresh=refresh)
        results.append(analyze_cycle(
            h=h, raw_q=d["raw_q"], pre_q=d["pre_q"], sigma=d["sigma"],
            skew=d["skew"], raw_eakf=d["raw_eakf"], pre_eakf=d["pre_eakf"],
            nr=d["nr"], mask=d["mask"],
        ))
    return write_outputs(results, out)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="WC ocean/assimilation root directory")
    p.add_argument("--pathway", required=True, help="directory containing fig6_NN.npz")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--refresh", action="store_true",
                   help="ignore cached member moments and recompute")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args.root, args.pathway, args.out, refresh=args.refresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
