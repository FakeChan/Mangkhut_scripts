#!/usr/bin/env python3
"""Extract air-sea interface statistics for the Mangkhut WC/SC experiments."""
from __future__ import annotations
import argparse, csv, json, math, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache, mwr_pathway, plot_rmse

GROUPS = tuple(mwr_pathway.GROUPS)
N_OCEAN, N_ATM = 12, 17
MEMBERS = tuple(f"{i:03d}" for i in range(1, 51))
EXCLUDED_0830 = ("033", "048")
EXCLUDED_TIME = datetime(2018, 9, 10, 8, 30)
NR_BUFFER_KM, MISSING_LIMIT = 250.0, 1.0e20
REGION_NAMES = ("all_0_150", "inner_0_40", "outer_40_150", "coldwake_40_150_east", "coldwake_40_150_ne")
ANALYSIS_VARS = ("OM_TMP", "TSK", "T2", "WSPD10")
FORECAST_VARS = ("OM_TMP", "TSK", "T2", "HFX", "LH", "WSPD10")
FLUX_VARS = ("HFX", "LH")
CONTRASTS = (
    ("ERR_WC_EAKF", ("WC", "EAKF"), None, True), ("ERR_WC_QCF", ("WC", "QCF_RHF"), None, True),
    ("ERR_SC_EAKF", ("SC", "EAKF"), None, True), ("ERR_SC_QCF", ("SC", "QCF_RHF"), None, True),
    ("SC_minus_WC_EAKF", ("SC", "EAKF"), ("WC", "EAKF"), False), ("SC_minus_WC_QCF", ("SC", "QCF_RHF"), ("WC", "QCF_RHF"), False),
    ("QCF_minus_EAKF_WC", ("WC", "QCF_RHF"), ("WC", "EAKF"), False), ("QCF_minus_EAKF_SC", ("SC", "QCF_RHF"), ("SC", "EAKF"), False),
)
BIAS_COLUMNS = ("time", "cycle", "lead", "stage", "region", "coupling", "filter", "variable", "npoints", "n_members", "ens_mean", "nr_mean", "bias", "std", "rmse", "bias_sq", "std_sq", "mse")
FLUX_COLUMNS = ("time", "cycle", "lead", "region", "flux_var", "contrast", "npoints", "n_members", "alpha", "proxy_corr", "actual_rmse", "actual_rmse_diff", "proxy_rmse", "proxy_mse_diff", "thermo_mean", "dyn_mean", "thermo_rms", "dyn_rms", "thermo_mse", "dyn_mse", "cross_mse", "thermo_mse_diff", "dyn_mse_diff", "cross_mse_diff", "u10_rmse", "u10_bias", "dX_rmse", "dX_bias")
OCEAN_COLUMNS = ("time", "cycle", "lead", "stage", "region", "coupling", "filter", "level", "depth_m", "npoints", "n_members", "ens_mean", "nr_mean", "bias", "std", "rmse", "om_ml_mean", "nr_om_ml_mean")
ATM_COLUMNS = ("time", "cycle", "lead", "stage", "region", "coupling", "filter", "variable", "level", "height_m", "npoints", "n_members", "ens_mean", "nr_mean", "bias", "std", "rmse", "pblh_mean", "nr_pblh_mean")
ATMOSPHERE_FIELDS = ("T_phys", "QVAPOR")
BASE_COMMON_FIELDS = ("OM_TMP", "OM_DEPTH", "OM_ML", "TSK", "T2", "Q2", "WSPD10", "PSFC", "PBLH", "T_phys", "QVAPOR", "z_m")
NR_SPECS = (("OM_TMP", N_OCEAN), ("OM_DEPTH", N_OCEAN), ("OM_ML", None), ("TSK", None), ("T2", None), ("Q2", None),
    ("U10", None), ("V10", None), ("PSFC", None), ("PBLH", None), ("HFX", None), ("LH", None),
    ("T", N_ATM), ("P", N_ATM), ("PB", N_ATM), ("QVAPOR", N_ATM), ("PH", N_ATM + 1), ("PHB", N_ATM + 1))
def _time_str(t): return t.strftime("%Y-%m-%d_%H:%M:%S")
def _cycle_lead(t, stage):
    if stage == "analysis":
        hour = mwr_pathway.analysis_cycle_hour(t)
        if hour is None:
            raise ValueError(f"Not an analysis time: {_time_str(t)}")
        return int(hour), 0.0
    hour, lead = mwr_pathway.forecast_cycle_lead(t)
    return int(hour), float(lead)
def stages_for_time(t):
    out = (["analysis"] if mwr_pathway.analysis_cycle_hour(t) is not None else [])
    if mwr_pathway.is_forecast_time(t):
        out.append("forecast")
    return tuple(out)
def members_for(t, stage):
    return tuple(m for m in MEMBERS if not (stage == "forecast" and t == EXCLUDED_TIME and m in EXCLUDED_0830))
def _clean(data, fill_value=None):
    out = np.ma.filled(np.ma.asarray(data, dtype=np.float64), np.nan).astype(np.float64, copy=True)
    if fill_value is not None:
        try:
            fv = float(np.ma.filled(fill_value, np.nan))
        except (TypeError, ValueError):
            fv = np.nan
        if np.isfinite(fv):
            out[out == fv] = np.nan
    out[np.abs(out) > MISSING_LIMIT] = np.nan
    return out
def _read_full(nc, name):
    var = nc.variables[name]
    return _clean(var[:] if getattr(var, "ndim", None) == 2 else var[0], getattr(var, "_FillValue", None))
def _read_slice(nc, name, ys, xs, nlev=None):
    var = nc.variables[name]
    ndim = getattr(var, "ndim", None)
    if nlev is None:
        raw = var[ys, xs] if ndim == 2 else var[0, ys, xs]
    else:
        raw = var[slice(0, nlev), ys, xs] if ndim == 3 else var[0, slice(0, nlev), ys, xs]
    return _clean(raw, getattr(var, "_FillValue", None))
def _read_nr_var(nc, name, nlev=None):
    var = nc.variables[name]
    ndim = getattr(var, "ndim", None)
    if nlev is None:
        raw = var[0] if ndim is None or ndim >= 3 else var[:]
    else:
        raw = var[0, slice(0, nlev)] if ndim is None or ndim >= 4 else var[slice(0, nlev)]
    return _clean(raw, getattr(var, "_FillValue", None))
def _read_center(root, t):
    fn, value = plot_rmse.read_nr_tc_center, None
    for args in ((t,), (plot_rmse.nr_file(root, t),), (root, t), ((root, t),)):
        try:
            value = fn(*args)
            break
        except (TypeError, AttributeError, FileNotFoundError, KeyError, AssertionError):
            pass
    if value is None:
        raise ValueError(f"Could not read NR TC center for {_time_str(t)}")
    if isinstance(value, dict):
        return float(value.get("lat", value.get("center_lat"))), float(value.get("lon", value.get("center_lon")))
    if hasattr(value, "lat") and hasattr(value, "lon"):
        return float(value.lat), float(value.lon)
    vals = tuple(value)
    if len(vals) == 3 and isinstance(vals[0], datetime):
        vals = vals[1:]
    return float(vals[0]), float(vals[1])
def _wrap_lon(lon, lon0): return lon0 + ((np.asarray(lon) - lon0 + 180.0) % 360.0 - 180.0)
def _member_path(root, t, stage, group, member, cycle_hour):
    _, exp, filt = group
    return (mwr_pathway.analysis_path(root, exp, filt, cycle_hour, member) if stage == "analysis"
            else plot_rmse.member_file(root, exp, filt, member, t))
def _stats(a, b):
    if a.size == 0:
        return {k: float("nan") for k in ("ens_mean", "nr_mean", "bias", "std", "rmse", "bias_sq", "std_sq", "mse")}
    diff = a - b
    bias, mse = float(np.mean(diff)), float(np.mean(diff * diff))
    bias_sq, var_mse = bias * bias, mse - bias * bias
    std_sq = max(0.0, float(var_mse)) if np.isfinite(var_mse) else float("nan")
    return {"ens_mean": float(np.mean(a)), "nr_mean": float(np.mean(b)), "bias": bias,
        "std": math.sqrt(std_sq) if np.isfinite(std_sq) else float("nan"),
        "rmse": math.sqrt(mse) if np.isfinite(mse) else float("nan"),
        "bias_sq": bias_sq, "std_sq": std_sq, "mse": mse}
def _mean(arr, mask):
    vals = arr[mask]
    return float(np.mean(vals)) if vals.size else float("nan")
def _rmse(a, b, mask):
    if not np.any(mask):
        return float("nan")
    mse = float(np.mean((a[mask] - b[mask]) ** 2))
    return math.sqrt(max(0.0, mse)) if np.isfinite(mse) else float("nan")
def _corr(a, b):
    if a.size < 2:
        return float("nan")
    da, db = a - np.mean(a), b - np.mean(b)
    den = math.sqrt(float(np.mean(da * da)) * float(np.mean(db * db)))
    return float(np.mean(da * db) / den) if np.isfinite(den) and den > 0.0 else float("nan")
def saturation_specific_humidity(tsk, psfc):
    """Bolton (1980) seawater saturation specific humidity (kg kg-1)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        tc = tsk - 273.15
        es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
        return np.asarray(0.98 * (0.62197 * es) / np.maximum(psfc - 0.37803 * es, 1.0), dtype=np.float64)
def _prepare_grid(nc, center):
    lats, lons, landmask = (_read_full(nc, n) for n in ("XLAT", "XLONG", "LANDMASK"))
    clat, clon = center
    dist = plot_rmse.latlon_distance_km(lats, _wrap_lon(lons, clon), clat, clon)
    sel = dist <= plot_rmse.INNER_RADIUS_KM
    if not np.any(sel):
        raise ValueError("No grid points within 150 km of NR TC center")
    rows, cols = np.nonzero(sel)
    ys, xs = slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1)
    lat_c, lon_c = lats[ys, xs], lons[ys, xs]
    x, y = mwr_cache.relative_km(lat_c, lon_c, clat, clon)
    r, outer = np.hypot(x, y), (np.hypot(x, y) > 40.0) & (np.hypot(x, y) <= plot_rmse.INNER_RADIUS_KM)
    regions = {"all_0_150": r <= plot_rmse.INNER_RADIUS_KM, "inner_0_40": r <= 40.0, "outer_40_150": outer,
        "coldwake_40_150_east": outer & (x > 0.0), "coldwake_40_150_ne": outer & (x > 0.0) & (y > 0.0)}
    return {"ys": ys, "xs": xs, "lat": lat_c, "lon": lon_c, "dist": dist[ys, xs], "landmask": landmask[ys, xs], "regions": regions}
def _read_member(nc, stage, ys, xs, read_depth):
    f = {"OM_TMP": _read_slice(nc, "OM_TMP", ys, xs, N_OCEAN), "OM_ML": _read_slice(nc, "OM_ML", ys, xs)}
    if read_depth:
        f["OM_DEPTH"] = _read_slice(nc, "OM_DEPTH", ys, xs, N_OCEAN)
    for name in ("TSK", "T2", "Q2", "U10", "V10", "PSFC", "PBLH") + (("HFX", "LH") if stage == "forecast" else ()):
        f[name] = _read_slice(nc, name, ys, xs)
    f["WSPD10"] = np.hypot(f.pop("U10"), f.pop("V10"))
    t, p, pb = (_read_slice(nc, n, ys, xs, N_ATM) for n in ("T", "P", "PB"))
    f["T_phys"] = (t + 300.0) * ((p + pb) / 100000.0) ** (287.05 / 1004.5)
    f["QVAPOR"] = _read_slice(nc, "QVAPOR", ys, xs, N_ATM)
    ph, phb = (_read_slice(nc, n, ys, xs, N_ATM + 1) for n in ("PH", "PHB"))
    z_w = (ph + phb) / 9.81
    f["z_m"] = 0.5 * (z_w[:-1] + z_w[1:])
    return f
def _check_member_finite(fields, ocean_check, path):
    for name, arr in fields.items():
        if not np.isfinite(arr[..., ocean_check]).any():
            raise ValueError(f"Member {path} has zero finite ocean points within 150 km for {name}")
def _accumulate(acc, fields):
    if acc is None:
        acc = {n: [np.zeros_like(a, dtype=np.float64), np.zeros(a.shape, dtype=np.int16)] for n, a in fields.items()}
    for name in acc:
        arr, ok = fields[name], np.isfinite(fields[name])
        total, count = acc[name]
        total += np.where(ok, arr, 0.0)
        count += ok
    return acc
def _finish_acc(acc):
    return {n: np.divide(s, c, out=np.full(s.shape, np.nan, dtype=np.float64), where=c > 0) for n, (s, c) in acc.items()}
def _common_mask(stage, grid, groups, nr):
    base = ((grid["dist"] <= plot_rmse.INNER_RADIUS_KM) & (grid["landmask"] == 0.0)
            & np.isfinite(nr["LANDMASK"]) & (np.abs(nr["LANDMASK"]) <= 1.0e-6))
    names = BASE_COMMON_FIELDS + (("HFX", "LH") if stage == "forecast" else ())
    for source in (*groups.values(), nr):
        for name in names:
            arr = source.get(name)
            if arr is not None:
                base &= np.isfinite(arr).all(axis=0) if arr.ndim == 3 else np.isfinite(arr)
    return base
def _interpolate_nr(root, t, grid, center):
    path = plot_rmse.nr_file(root, t)
    with Dataset(path) as nc:
        lat, lon, landmask = (_read_full(nc, n) for n in ("XLAT", "XLONG", "LANDMASK"))
        raw = {name: _read_nr_var(nc, name, nlev) for name, nlev in NR_SPECS}
    wspd10 = np.hypot(raw["U10"], raw["V10"])
    t_phys = (raw["T"] + 300.0) * ((raw["P"] + raw["PB"]) / 100000.0) ** (287.05 / 1004.5)
    z_w = (raw["PH"] + raw["PHB"]) / 9.81
    z_m = 0.5 * (z_w[:-1] + z_w[1:])
    channels = [arr[k] for name in ("OM_TMP", "OM_DEPTH") for arr in (raw[name],) for k in range(arr.shape[0])]
    channels += [raw[n] for n in ("OM_ML", "TSK", "T2", "Q2")] + [wspd10] + [raw[n] for n in ("PSFC", "PBLH", "HFX", "LH")]
    channels += [arr[k] for arr in (t_phys, raw["QVAPOR"], z_m) for k in range(arr.shape[0])]
    channels.append(landmask)
    clat, clon = center
    sel = plot_rmse.latlon_distance_km(lat, _wrap_lon(lon, clon), clat, clon) <= NR_BUFFER_KM
    pts = np.column_stack((_wrap_lon(lon[sel], clon), lat[sel]))
    vals = np.stack([ch[sel] for ch in channels], axis=1)
    ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals).all(axis=1)
    if int(ok.sum()) < 3:
        raise ValueError(f"Not enough NR points within {NR_BUFFER_KM} km: {path}")
    interp = LinearNDInterpolator(pts[ok], vals[ok], fill_value=np.nan)
    tgt_lon = _wrap_lon(grid["lon"], clon)
    try:
        out = np.asarray(interp(tgt_lon, grid["lat"]), dtype=np.float64)
    except (TypeError, ValueError, IndexError, RuntimeError):
        out = np.asarray(interp(tgt_lon.ravel(), grid["lat"].ravel()), dtype=np.float64)
    n_ch = len(channels)
    if out.size != grid["lat"].size * n_ch:
        raise ValueError(f"Unexpected NR interpolation shape {out.shape}")
    out = out.reshape(grid["lat"].shape + (n_ch,))
    idx = 0

    def take(n=0):
        nonlocal idx
        if n:
            block, idx = np.moveaxis(out[..., idx:idx + n], -1, 0), idx + n
            return block
        block, idx = out[..., idx], idx + 1
        return block

    result = {"OM_TMP": take(N_OCEAN), "OM_DEPTH": take(N_OCEAN)}
    result.update({key: take() for key in ("OM_ML", "TSK", "T2", "Q2", "WSPD10", "PSFC", "PBLH", "HFX", "LH")})
    result.update({key: take(N_ATM) for key in ("T_phys", "QVAPOR", "z_m")})
    result["LANDMASK"] = take()
    if idx != n_ch:
        raise ValueError("NR channel count mismatch")
    return result
def _compute_stage(root, t, stage, grid, nr, shared_nc=None):
    cycle_hour, lead = _cycle_lead(t, stage)
    members, ys, xs = members_for(t, stage), grid["ys"], grid["xs"]
    ocean_check = (grid["dist"] <= plot_rmse.INNER_RADIUS_KM) & (grid["landmask"] == 0.0)
    group_results = {}
    for gi, group in enumerate(GROUPS):
        short, _, filt = group
        acc, depth = None, None
        for mi, member in enumerate(members):
            read_depth = mi == 0
            path = _member_path(root, t, stage, group, member, cycle_hour)
            if gi == 0 and mi == 0 and shared_nc is not None:
                fields = _read_member(shared_nc, stage, ys, xs, read_depth)
            else:
                with Dataset(path) as nc:
                    fields = _read_member(nc, stage, ys, xs, read_depth)
            if read_depth:
                depth = fields.pop("OM_DEPTH")
                if not np.isfinite(depth[..., ocean_check]).any():
                    raise ValueError(f"Member {path} has zero finite ocean points within 150 km for OM_DEPTH")
            _check_member_finite(fields, ocean_check, path)
            acc = _accumulate(acc, fields)
        result = _finish_acc(acc)
        result["OM_DEPTH"] = depth
        group_results[(short, filt)] = result
    return {"stage": stage, "cycle": cycle_hour, "lead": lead, "n_members": len(members),
            "groups": group_results, "common": _common_mask(stage, grid, group_results, nr)}
def _bias_rows(t_str, stage_data, grid, nr):
    rows = []
    stage = stage_data["stage"]
    variables = ANALYSIS_VARS if stage == "analysis" else FORECAST_VARS
    for (short, filt), group in stage_data["groups"].items():
        for region in REGION_NAMES:
            mask = stage_data["common"] & grid["regions"][region]
            npts = int(np.count_nonzero(mask))
            for variable in variables:
                ens = group["OM_TMP"][0] if variable == "OM_TMP" else group[variable]
                truth = nr["OM_TMP"][0] if variable == "OM_TMP" else nr[variable]
                rows.append({"time": t_str, "cycle": stage_data["cycle"], "lead": stage_data["lead"],
                    "stage": stage, "region": region, "coupling": short, "filter": filt, "variable": variable,
                    "npoints": npts, "n_members": stage_data["n_members"], **_stats(ens[mask], truth[mask])})
    return rows
def _flux_inputs(data):
    qs = saturation_specific_humidity(data["TSK"], data["PSFC"])
    return data["WSPD10"], data["TSK"] - data["T2"], qs - data["Q2"]
def _decomp(alpha, u1, x1, u2, x2):
    return alpha * 0.5 * (u1 + u2) * (x1 - x2), alpha * 0.5 * (x1 + x2) * (u1 - u2)
def _flux_rows(t_str, stage_data, grid, nr):
    if stage_data["stage"] != "forecast":
        return []
    common, rows = stage_data["common"], []
    mask_all = common & grid["regions"]["all_0_150"]
    for flux_var in FLUX_VARS:
        u_nr, dt_nr, dq_nr = _flux_inputs(nr)
        dx_nr = dt_nr if flux_var == "HFX" else dq_nr
        f_nr, raw_nr, actual_nr = nr[flux_var], u_nr[mask_all] * dx_nr[mask_all], nr[flux_var][mask_all]
        denom = float(np.sum(raw_nr * raw_nr)) if raw_nr.size else 0.0
        alpha = float(np.sum(raw_nr * actual_nr) / denom) if raw_nr.size and np.isfinite(denom) and denom > 0.0 else float("nan")
        proxy_corr = _corr(actual_nr, alpha * raw_nr) if np.isfinite(alpha) else float("nan")
        entities = {"NR": (u_nr, dx_nr, f_nr)}
        for key, grp in stage_data["groups"].items():
            gU, gT, gQ = _flux_inputs(grp)
            entities[key] = (gU, gT if flux_var == "HFX" else gQ, grp[flux_var])
        for region in REGION_NAMES:
            mask = common & grid["regions"][region]
            npts = int(np.count_nonzero(mask)); ones = np.ones(npts, dtype=bool)
            un, uxn = (u_nr[mask], dx_nr[mask]) if npts else (np.empty(0), np.empty(0))
            for contrast, key_a, key_b, is_err in CONTRASTS:
                ua_f, dxa_f, fa_f = entities[key_a]
                ub_f, dxb_f, fb_f = entities["NR" if key_b is None else key_b]
                if npts:
                    ua, dxa, fa, ub, dxb, fb = ua_f[mask], dxa_f[mask], fa_f[mask], ub_f[mask], dxb_f[mask], fb_f[mask]
                    proxy_rmse = _rmse(alpha * ua * dxa, alpha * ub * dxb, ones)
                    thermo, dyn = _decomp(alpha, ua, dxa, ub, dxb)
                    tm, dm, cm = float(np.mean(thermo * thermo)), float(np.mean(dyn * dyn)), float(2.0 * np.mean(thermo * dyn))
                    thermo_mean, dyn_mean = float(np.mean(thermo)), float(np.mean(dyn))
                    du, ddx = ua - ub, dxa - dxb
                    u10_bias, dx_bias = float(np.mean(du)), float(np.mean(ddx))
                    u10_rmse, dx_rmse = math.sqrt(max(0.0, float(np.mean(du * du)))), math.sqrt(max(0.0, float(np.mean(ddx * ddx))))
                    actual_rmse = _rmse(fa, fb, ones) if is_err else float("nan")
                else:
                    proxy_rmse = thermo_mean = dyn_mean = tm = dm = cm = actual_rmse = u10_rmse = u10_bias = dx_rmse = dx_bias = float("nan")
                if is_err:
                    actual_rmse_diff = proxy_mse_diff = thermo_mse_diff = dyn_mse_diff = cross_mse_diff = float("nan")
                else:
                    actual_rmse_diff = _rmse(fa_f, f_nr, mask) - _rmse(fb_f, f_nr, mask)
                    if npts and np.isfinite(alpha):
                        ta, da = _decomp(alpha, ua, dxa, un, uxn)
                        tb, db = _decomp(alpha, ub, dxb, un, uxn)
                        ea, eb = ta + da, tb + db
                        proxy_mse_diff, thermo_mse_diff = float(np.mean(ea * ea - eb * eb)), float(np.mean(ta * ta - tb * tb))
                        dyn_mse_diff, cross_mse_diff = float(np.mean(da * da - db * db)), float(2.0 * np.mean(ta * da - tb * db))
                    else:
                        proxy_mse_diff = thermo_mse_diff = dyn_mse_diff = cross_mse_diff = float("nan")
                thermo_rms = math.sqrt(max(0.0, tm)) if np.isfinite(tm) else float("nan")
                dyn_rms = math.sqrt(max(0.0, dm)) if np.isfinite(dm) else float("nan")
                rows.append({"time": t_str, "cycle": stage_data["cycle"], "lead": stage_data["lead"], "region": region,
                    "flux_var": flux_var, "contrast": contrast, "npoints": npts, "n_members": stage_data["n_members"],
                    "alpha": alpha, "proxy_corr": proxy_corr, "actual_rmse": actual_rmse, "actual_rmse_diff": actual_rmse_diff,
                    "proxy_rmse": proxy_rmse, "proxy_mse_diff": proxy_mse_diff, "thermo_mean": thermo_mean,
                    "dyn_mean": dyn_mean, "thermo_rms": thermo_rms, "dyn_rms": dyn_rms, "thermo_mse": tm, "dyn_mse": dm,
                    "cross_mse": cm, "thermo_mse_diff": thermo_mse_diff, "dyn_mse_diff": dyn_mse_diff,
                    "cross_mse_diff": cross_mse_diff, "u10_rmse": u10_rmse, "u10_bias": u10_bias, "dX_rmse": dx_rmse, "dX_bias": dx_bias})
    return rows
def _profile_rows(t_str, stage_data, grid, nr):
    ocean_rows, atm_rows = [], []
    for (short, filt), group in stage_data["groups"].items():
        for region in REGION_NAMES:
            mask = stage_data["common"] & grid["regions"][region]
            npts = int(np.count_nonzero(mask))
            base = {"time": t_str, "cycle": stage_data["cycle"], "lead": stage_data["lead"], "stage": stage_data["stage"],
                    "region": region, "coupling": short, "filter": filt}
            om_ml, nr_om_ml = _mean(group["OM_ML"], mask), _mean(nr["OM_ML"], mask)
            for level in range(N_OCEAN):
                st = _stats(group["OM_TMP"][level][mask], nr["OM_TMP"][level][mask])
                ocean_rows.append({**base, "level": level, "depth_m": _mean(group["OM_DEPTH"][level], mask), "npoints": npts,
                    "n_members": stage_data["n_members"], "ens_mean": st["ens_mean"], "nr_mean": st["nr_mean"],
                    "bias": st["bias"], "std": st["std"], "rmse": st["rmse"], "om_ml_mean": om_ml, "nr_om_ml_mean": nr_om_ml})
            pblh, nr_pblh = _mean(group["PBLH"], mask), _mean(nr["PBLH"], mask)
            for variable in ATMOSPHERE_FIELDS:
                for level in range(N_ATM):
                    st = _stats(group[variable][level][mask], nr[variable][level][mask])
                    atm_rows.append({**base, "variable": variable, "level": level, "height_m": _mean(group["z_m"][level], mask),
                        "npoints": npts, "n_members": stage_data["n_members"], "ens_mean": st["ens_mean"], "nr_mean": st["nr_mean"],
                        "bias": st["bias"], "std": st["std"], "rmse": st["rmse"], "pblh_mean": pblh, "nr_pblh_mean": nr_pblh})
    return ocean_rows, atm_rows
def compute_time(root, t):
    root, result = Path(root), {"bias": [], "flux": [], "ocean": [], "atm": []}
    stages = stages_for_time(t)
    if not stages:
        return result
    center, t_str = _read_center(root, t), _time_str(t)
    first_stage, first_group = stages[0], GROUPS[0]
    first_cycle, _ = _cycle_lead(t, first_stage)
    first_path = _member_path(root, t, first_stage, first_group, "001", first_cycle)
    with Dataset(first_path) as first_nc:
        grid = _prepare_grid(first_nc, center)
        nr = _interpolate_nr(root, t, grid, center)
        for index, stage in enumerate(stages):
            data = _compute_stage(root, t, stage, grid, nr, first_nc if index == 0 else None)
            result["bias"].extend(_bias_rows(t_str, data, grid, nr))
            ocean_rows, atm_rows = _profile_rows(t_str, data, grid, nr)
            result["ocean"].extend(ocean_rows)
            result["atm"].extend(atm_rows)
            result["flux"].extend(_flux_rows(t_str, data, grid, nr))
    return result
def _cache_path(out_dir, t): return Path(out_dir) / "cache" / f"{t:%H%M}.npz"
def _save_cache(path, t, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.npz", dir=str(path.parent))
    os.close(fd)
    try:
        np.savez(tmp, time=np.array(_time_str(t)), rows_json=np.array(json.dumps(result, allow_nan=True)))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
def _load_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        payload = archive["rows_json"]
    return json.loads(str(payload.item()) if payload.ndim == 0 else str(payload))
def _run_task(root_str, out_dir_str, t, force):
    root, out_dir = Path(root_str), Path(out_dir_str)
    cache = _cache_path(out_dir, t)
    if cache.exists() and not force:
        try:
            return _load_cache(cache)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    result = compute_time(root, t)
    _save_cache(cache, t, result)
    return result
def _atomic_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
def write_outputs(out_dir, results):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = {key: [] for key in ("bias", "flux", "ocean", "atm")}
    for result in results:
        for key in merged:
            merged[key].extend(result.get(key, []))
    _atomic_csv(out_dir / "bias_std_timeseries.csv", BIAS_COLUMNS, merged["bias"])
    _atomic_csv(out_dir / "flux_decomp_timeseries.csv", FLUX_COLUMNS, merged["flux"])
    _atomic_csv(out_dir / "vertical_ocean_profiles.csv", OCEAN_COLUMNS, merged["ocean"])
    _atomic_csv(out_dir / "vertical_atm_profiles.csv", ATM_COLUMNS, merged["atm"])
def _run_task_star(args): return _run_task(*args)
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=plot_rmse.ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache").mkdir(parents=True, exist_ok=True)
    times, workers = sorted(mwr_pathway.valid_times()), max(1, int(args.workers))
    if workers == 1 or len(times) <= 1:
        results = [_run_task(str(args.root), str(out_dir), t, args.force) for t in times]
    else:
        tasks = [(str(args.root), str(out_dir), t, args.force) for t in times]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_task_star, tasks))
    write_outputs(out_dir, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
