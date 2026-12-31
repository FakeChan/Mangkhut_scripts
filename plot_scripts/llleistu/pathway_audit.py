#!/usr/bin/env python3
"""Audit OM_TMP fig6 pathway stages against DART means on native d02 (nearest_domain_edge_km = NR TC center to nearest d02 edge; equal-weight common finite mask)."""
from __future__ import annotations
import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import plot_rmse

EXPERIMENT = "oceanAssim1Run1"
FILTERS = ("EAKF", "QCF_RHF")
CYCLE_HOURS = (0, 3, 6)
BASE_TIME = datetime(2018, 9, 10, 0, 0)
FIG6_KEYS = ("x", "y", "nr", "prior", "analysis", "increment", "gain")
DART_FILES = {"pre": "preassim_mean_d02.nc", "post": "postassim_mean_d02.nc", "output": "output_mean_d02.nc"}
REGIONS = (("0-50km", 0.0, 50.0), ("0-75km", 0.0, 75.0), ("0-100km", 0.0, 100.0), ("0-150km", 0.0, 150.0), ("100-150km", 100.0, 150.0))
COLUMNS = "cycle region filter npoints nearest_domain_edge_km rmse_raw_prior rmse_preassim rmse_postassim rmse_output rmse_analysis mean_mse_gain_raw_to_pre mean_mse_gain_pre_to_post mean_mse_gain_post_to_analysis mean_mse_gain_total additivity_residual additivity_ok rms_output_vs_analysis rms_increment correct_sign_fraction overshoot_fraction improved_fraction qcf_analysis_better_fraction".split()
METRIC_KEYS = COLUMNS[5:-1]
XY_ATOL_KM = 1.0e-6
ADDITIVITY_RTOL = 1.0e-9

def cycle_tag(hour: int) -> str:
    return (BASE_TIME + timedelta(hours=int(hour))).strftime("%d_%H_%M")

def _as_2d(raw, path: Path, name: str) -> np.ndarray:
    arr = np.asarray(np.ma.filled(np.ma.asarray(raw, dtype=float), np.nan), float)
    if arr.ndim != 2:
        raise ValueError(f"{path}: {name} expected 2-D, got {arr.shape}")
    return arr

def load_fig6(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing fig6 NPZ: {path}")
    with np.load(path, allow_pickle=False) as npz:
        fig = {k: np.asarray(npz[k], dtype=float) for k in FIG6_KEYS}
    shape = fig["x"].shape
    if fig["x"].ndim != 2 or any(fig[k].shape != shape for k in ("y", "nr")):
        raise ValueError(f"{path}: bad fig6 shapes")
    if any(fig[k].shape != (2,) + shape for k in ("prior", "analysis", "increment", "gain")):
        raise ValueError(f"{path}: bad fig6 stack shapes")
    return fig

def read_grid(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Dataset(str(path)) as nc:
        out = []
        for name in ("XLAT", "XLONG"):
            var = nc.variables[name]
            out.append(_as_2d(var[0] if var.ndim >= 3 else var[:], path, name))
    lats, lons = out
    if lats.shape != lons.shape or not (np.isfinite(lats).all() and np.isfinite(lons).all()):
        raise ValueError(f"{path}: invalid XLAT/XLONG")
    return lats, lons

def read_om_tmp_surface(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with Dataset(str(path)) as nc:
        var = nc.variables["OM_TMP"]
        raw = var[0, 0] if var.ndim >= 4 else var[0] if var.ndim == 3 else var[:]
        return _as_2d(raw, path, "OM_TMP")

def reconstruct_geometry(root: Path, hour: int, fig: dict, path: Path) -> dict:
    an_path = Path(root) / EXPERIMENT / "EAKF" / "analysis" / cycle_tag(hour) / "analysis_d02.mem001"
    if not an_path.is_file():
        raise FileNotFoundError(an_path)
    lats, lons = read_grid(an_path)
    clat, clon, _ = plot_rmse.read_nr_tc_center(plot_rmse.nr_file(Path(root), BASE_TIME + timedelta(hours=hour)))
    dist = plot_rmse.latlon_distance_km(lats, lons, clat, clon)
    disk = dist <= float(plot_rmse.INNER_RADIUS_KM)
    if not disk.any():
        raise ValueError(f"No d02 points within radius at {cycle_tag(hour)}")
    r, c = np.where(disk.any(axis=1))[0], np.where(disk.any(axis=0))[0]
    ys, xs = slice(int(r[0]), int(r[-1]) + 1), slice(int(c[0]), int(c[-1]) + 1)
    x, y = mwr_cache.relative_km(lats, lons, clat, clon)
    for name, got, exp in (("x", fig["x"], x[ys, xs]), ("y", fig["y"], y[ys, xs])):
        diff = float(np.max(np.abs(got - exp))) if got.shape == exp.shape and got.size else np.inf
        if not np.isfinite(diff) or diff > XY_ATOL_KM:
            raise ValueError(f"{path}: {name} mismatch vs bbox (max|diff|={diff} km)")
    elats = np.concatenate((lats[0, :], lats[-1, :], lats[1:-1, 0], lats[1:-1, -1]))
    elons = np.concatenate((lons[0, :], lons[-1, :], lons[1:-1, 0], lons[1:-1, -1]))
    edge_km = float(np.min(plot_rmse.latlon_distance_km(elats, elons, clat, clon)))
    return {"lats": lats, "dist": dist, "slice": (ys, xs), "edge_km": edge_km}

def load_dart_crops(root: Path, hour: int, geom: dict) -> dict:
    ys, xs = geom["slice"]
    out = {}
    for filt in FILTERS:
        out[filt] = {}
        for key, fname in DART_FILES.items():
            path = Path(root) / EXPERIMENT / filt / "dart" / cycle_tag(hour) / "ocean" / "work" / fname
            arr = read_om_tmp_surface(path)
            if arr.shape != geom["lats"].shape:
                raise ValueError(f"{path}: OM_TMP shape {arr.shape} != native d02 {geom['lats'].shape}")
            out[filt][key] = arr[ys, xs]
    return out

def all_field_mask(fig: dict, dart: dict) -> np.ndarray:
    mask = np.isfinite(fig["nr"]) & np.isfinite(fig["x"]) & np.isfinite(fig["y"])
    arrays = [fig[k][fi] for fi in range(2) for k in ("prior", "analysis", "gain", "increment")]
    arrays += [dart[f][k] for f in FILTERS for k in DART_FILES]
    for arr in arrays:
        mask &= np.isfinite(arr)
    return mask

def region_mask(dist: np.ndarray, lo: float, hi: float) -> np.ndarray:
    mask = dist <= float(hi)
    return mask & (dist > float(lo)) if lo > 0.0 else mask

def _metrics(nr, raw, ana, gain, inc, pre, post, output) -> dict:
    if nr.size == 0:
        out = {k: np.nan for k in METRIC_KEYS}
        out["additivity_ok"] = False
        return out

    def mse(a):
        return float(np.mean((a - nr) ** 2))

    m_raw, m_pre, m_post, m_ana = mse(raw), mse(pre), mse(post), mse(ana)
    g1, g2, g3 = m_raw - m_pre, m_pre - m_post, m_post - m_ana
    total = m_raw - m_ana
    resid = total - (g1 + g2 + g3)
    scale = max(1.0, abs(total), abs(g1), abs(g2), abs(g3))
    aligned = inc * (nr - raw) > 0.0
    return dict(
        rmse_raw_prior=np.sqrt(m_raw), rmse_preassim=np.sqrt(m_pre),
        rmse_postassim=np.sqrt(m_post), rmse_output=np.sqrt(mse(output)),
        rmse_analysis=np.sqrt(m_ana),
        mean_mse_gain_raw_to_pre=g1, mean_mse_gain_pre_to_post=g2,
        mean_mse_gain_post_to_analysis=g3, mean_mse_gain_total=total,
        additivity_residual=resid,
        additivity_ok=bool(abs(resid) <= ADDITIVITY_RTOL * scale),
        rms_output_vs_analysis=float(np.sqrt(np.mean((output - ana) ** 2))),
        rms_increment=float(np.sqrt(np.mean(inc ** 2))),
        correct_sign_fraction=float(np.mean(aligned)),
        overshoot_fraction=float(np.mean(aligned & (gain < 0.0))),
        improved_fraction=float(np.mean(gain > 0.0)),
    )

def audit(root: Path, out_dir: Path) -> list[dict]:
    root, out_dir = Path(root), Path(out_dir)
    rows = []
    for hour in CYCLE_HOURS:
        npz_path = out_dir / f"fig6_{hour:02d}.npz"
        fig = load_fig6(npz_path)
        geom = reconstruct_geometry(root, hour, fig, npz_path)
        dart = load_dart_crops(root, hour, geom)
        base_mask = all_field_mask(fig, dart)
        dist = geom["dist"][geom["slice"]]
        nr_all = fig["nr"]
        for region, lo, hi in REGIONS:
            mask = base_mask & region_mask(dist, lo, hi)
            n = int(mask.sum())
            if n:
                nr_m = nr_all[mask]
                qcf_better = float(np.mean((fig["analysis"][1][mask] - nr_m) ** 2
                                           < (fig["analysis"][0][mask] - nr_m) ** 2))
            else:
                qcf_better = np.nan
            for fi, filt in enumerate(FILTERS):
                d = dart[filt]
                m = _metrics(nr_all[mask], fig["prior"][fi][mask], fig["analysis"][fi][mask],
                             fig["gain"][fi][mask], fig["increment"][fi][mask],
                             d["pre"][mask], d["post"][mask], d["output"][mask])
                rows.append({"cycle": int(hour), "region": region, "filter": filt,
                             "npoints": n, "nearest_domain_edge_km": geom["edge_km"],
                             **m, "qcf_analysis_better_fraction": qcf_better})
    return rows

def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--out-dir", type=Path, required=True, help="existing mwr_pathway output directory")
    args = parser.parse_args(argv)
    if not args.out_dir.is_dir():
        parser.error(f"--out-dir is not a directory: {args.out_dir}")
    rows = audit(args.root, args.out_dir)
    path = args.out_dir / "fig6_stage_audit.csv"
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame.from_records(rows, columns=COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f"Saved {path} ({len(rows)} rows)")
    return path

if __name__ == "__main__":
    main()
