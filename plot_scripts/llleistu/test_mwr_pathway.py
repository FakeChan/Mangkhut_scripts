#!/usr/bin/env python3
"""Synthetic tests for mwr_pathway (DATA-only Fig6/Fig7 extraction)."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_ocean
import mwr_pathway as mp
import plot_rmse

CLAT, CLON = 20.0, 120.0
_MEMBER_OFF = np.arange(-8, 9) * 0.125
MLAT, MLON = np.meshgrid(CLAT + _MEMBER_OFF, CLON + _MEMBER_OFF, indexing="ij")
NR_LAT, NR_LON = np.meshgrid(
    np.arange(18.0, 22.001, 0.25), np.arange(118.0, 122.001, 0.25), indexing="ij")
INTEGRATION_MEMBERS = ["001", "033", "048"]
NR_LAND_IDX = (8, 10)          # NR land vertex, all times
MEMBER_LAND_TIME = datetime(2018, 9, 10, 1, 0)
MEMBER_LAND_IDX = (8, 8)
NC_LAND_TIME = datetime(2018, 9, 10, 2, 0)
NC_LAND_IDX = (8, 7)
INVALID_TIME = datetime(2018, 9, 10, 8, 30)
INVALID_INDEX = (8, 8)
OCEAN_LAYERS = 2
X_KM, Y_KM = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)


def nr_plane(var: str, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    if var == "TSK":
        return 295.0 + 0.5 * (lat - CLAT) + 0.3 * (lon - CLON)
    if var == "T2":
        return 300.0 + 0.4 * (lat - CLAT) + 0.2 * (lon - CLON)
    if var == "OM_TMP":
        return 298.0 + 0.25 * (lat - CLAT) - 0.15 * (lon - CLON)
    if var == "HFX":
        return 120.0 + 8.0 * (lat - CLAT) + 5.0 * (lon - CLON)
    raise ValueError(var)


def err_om(t_idx: int, gi: int, mi: int) -> np.ndarray:
    return (0.5 + 0.1 * gi + 0.07 * mi + 0.01 * mi * mi + 0.002 * t_idx
            + 0.001 * mi * X_KM + 0.002 * Y_KM)


def err_hfx(t_idx: int, gi: int, mi: int) -> np.ndarray:
    return (1.0 + 0.3 * gi + 0.2 * mi + 0.02 * t_idx
            + 0.01 * X_KM - 0.005 * Y_KM + 0.002 * mi * Y_KM)


def inc_formula(hour: int, fi: int, mi: int) -> np.ndarray:
    return (0.3 + 0.05 * hour + 0.1 * fi + 0.07 * mi
            + 0.01 * X_KM - 0.005 * Y_KM)


def wc00_err(mi: int) -> np.ndarray:
    return 0.2 * mi + 0.01 * X_KM + 0.02 * Y_KM


def t_idx_of(t: datetime) -> int:
    return int(round((t - (mp.BASE_TIME + timedelta(minutes=30)))
                     .total_seconds() / 1800.0))


def group_index(coupling: str, filt: str) -> int:
    for gi, (short, _, f) in enumerate(mp.GROUPS):
        if short == coupling and f == filt:
            return gi
    raise KeyError((coupling, filt))


def write_file(path: Path, stamp: str, lat: np.ndarray, lon: np.ndarray,
               landmask: np.ndarray | None = None,
               om_top: np.ndarray | None = None,
               hfx: np.ndarray | None = None,
               tsk: np.ndarray | None = None,
               t2: np.ndarray | None = None,
               psfc: np.ndarray | None = None,
               om_units: str = "k", hfx_units: str = "W m-2",
               times_value: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(path), "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("south_north", lat.shape[0])
        nc.createDimension("west_east", lat.shape[1])
        tv = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        tv[0, :] = np.frombuffer(
            (times_value if times_value is not None else stamp).encode(),
            dtype="S1")
        for name, arr in (("XLAT", lat), ("XLONG", lon), ("LANDMASK", landmask),
                          ("HFX", hfx), ("TSK", tsk), ("T2", t2),
                          ("PSFC", psfc)):
            if arr is None:
                continue
            var = nc.createVariable(name, "f4", ("Time", "south_north", "west_east"))
            if name == "HFX":
                var.units = hfx_units
            elif name in ("TSK", "T2"):
                var.units = "K"
            var[0] = np.asarray(arr, dtype=np.float32)
        if om_top is not None:
            nc.createDimension("ocean_layer_stag", OCEAN_LAYERS)
            var = nc.createVariable(
                "OM_TMP", "f4",
                ("Time", "ocean_layer_stag", "south_north", "west_east"),
                fill_value=np.float32(9.969209968386869e36))
            var.units = om_units
            if isinstance(om_top, np.ma.MaskedArray):
                var[0, 0] = om_top
                var[0, 1] = om_top + 1000.0
            else:
                var[0, 0] = np.asarray(om_top, dtype=np.float32)
                var[0, 1] = np.asarray(om_top + 1000.0, dtype=np.float32)


def _read_direct(path: Path, name: str) -> np.ndarray:
    with Dataset(str(path)) as nc:
        var = nc.variables[name]
        raw = var[0, 0] if name == "OM_TMP" else var[0]
        arr = np.ma.asarray(raw, dtype=np.float64)
        return np.asarray(np.ma.filled(arr, np.nan), dtype=np.float64)


def expected_masks(root: Path, t: datetime,
                   members: list[str] = INTEGRATION_MEMBERS) -> dict:
    tname = plot_rmse.wrf_time_name(t)
    nrf = plot_rmse.nr_file(root, t)
    nr_lats = _read_direct(nrf, "XLAT")
    nr_lons = _read_direct(nrf, "XLONG")
    nr_tsk = _read_direct(nrf, "TSK")
    nr_land = _read_direct(nrf, "LANDMASK")
    nr_t2 = _read_direct(nrf, "T2")
    nr_om = _read_direct(nrf, "OM_TMP")
    clat, clon, _ = plot_rmse.read_nr_tc_center(nrf)
    interp_tsk = mwr_ocean._nr_tsk_land_interpolator(
        nr_lats, nr_lons, nr_tsk, nr_land, clat, clon, nrf)
    res = np.asarray(interp_tsk(MLON, MLAT), dtype=np.float64)
    nr_on_tsk = res[..., 0]
    nr_ocean = mwr_ocean.nr_ocean_mask(nr_on_tsk, res[..., 1])
    interp_t2 = plot_rmse._nr_interpolator(
        nr_lats, nr_lons, nr_t2, clat, clon, "T2", nrf)
    t2_on = np.asarray(interp_t2(MLON, MLAT), dtype=np.float64)
    interp_om = plot_rmse._nr_interpolator(
        nr_lats, nr_lons, nr_om, clat, clon, "OM_TMP", nrf)
    om_on = np.asarray(interp_om(MLON, MLAT), dtype=np.float64)
    dist = plot_rmse.latlon_distance_km(MLAT, MLON, clat, clon)
    radius = dist <= plot_rmse.INNER_RADIUS_KM
    t2_base = radius & np.isfinite(t2_on)
    tsk_orig = radius & np.isfinite(nr_on_tsk)
    common = tsk_orig & nr_ocean
    if mp.is_forecast_time(t):
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        for exp, filt in mwr_cache.GROUPS:
            for member in members:
                if member in excluded_tsk:
                    continue
                path = plot_rmse.member_file(root, exp, filt, member, t)
                lm = _read_direct(path, "LANDMASK")
                common &= np.isfinite(lm) & (lm == 0.0)
    x, y = mwr_cache.relative_km(MLAT, MLON, clat, clon)
    return {
        "radius": radius, "t2_base": t2_base, "common": common,
        "nr_domain": radius & nr_ocean, "nr_ocean": nr_ocean,
        "om_on": om_on, "tsk_on": nr_on_tsk, "x": x, "y": y,
        "center": (clat, clon),
    }


def ens_score(var: str, t_idx: int, gi: int) -> float:
    if var == "T2":
        return round(12.3456789 + 0.111111111 * (t_idx + 1) + 0.017 * gi, 9)
    return round(23.4567891 + 0.222222222 * (t_idx + 1) + 0.019 * gi, 9)


def expected_nmembers(var: str, t: datetime, members: list[str]) -> int:
    if var == "T2":
        ex = set(mwr_cache.EXCLUSIONS["T2"].get(t, ()))
    else:
        ex = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
    return sum(1 for m in members if m not in ex)


def build_fixture(base: Path) -> dict:
    root = base / "root"
    ens_dir = base / "ens"
    out_dir = base / "out"
    ens_dir.mkdir(parents=True)

    members = INTEGRATION_MEMBERS
    all_times = mp.valid_times()
    ftimes = mp.forecast_times()
    t_index = {mp.plot_rmse.wrf_time_name(t): t_idx_of(t)
               for t_idx, t in enumerate(ftimes)}

    # NR files for all valid times.
    nr_land = np.zeros_like(NR_LAT)
    nr_land[NR_LAND_IDX] = 1.0
    psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
    nr_om = nr_plane("OM_TMP", NR_LAT, NR_LON)
    for t in all_times:
        stamp = plot_rmse.wrf_time_name(t)
        write_file(
            plot_rmse.nr_file(root, t), stamp, NR_LAT, NR_LON,
            landmask=nr_land, om_top=nr_om,
            hfx=nr_plane("HFX", NR_LAT, NR_LON),
            tsk=nr_plane("TSK", NR_LAT, NR_LON),
            t2=nr_plane("T2", NR_LAT, NR_LON), psfc=psfc)

    # Forecast wrfouts for the four WC/SC groups (033 present at 08:30 for
    # HFX; 033 and 048 carry fully masked OM_TMP[0,0] there).
    for t in ftimes:
        stamp = plot_rmse.wrf_time_name(t)
        t_idx = t_index[stamp]
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        active_union = set()
        for var in ("TSK", "OM_TMP", "HFX"):
            active_union.update(mp._active_members(var, t, members))
        for coupling, exp in mp.COUPLINGS:
            for filt in mp.FILTERS:
                gi = group_index(coupling, filt)
                for mi, member in enumerate(members):
                    if member not in active_union:
                        continue
                    lm = np.zeros_like(MLAT)
                    if t == MEMBER_LAND_TIME and exp == mp.WC_EXP and filt == "EAKF" and member == "001":
                        lm[MEMBER_LAND_IDX] = 1.0
                    om = nr_plane("OM_TMP", MLAT, MLON) + err_om(t_idx, gi, mi)
                    if t == INVALID_TIME and member in ("033", "048"):
                        om = np.ma.masked_all(MLAT.shape, dtype=np.float64)
                    hfx = nr_plane("HFX", MLAT, MLON) + err_hfx(t_idx, gi, mi)
                    if t == INVALID_TIME and member == "048":
                        hfx = hfx.copy()
                        hfx[INVALID_INDEX] = np.nan
                    write_file(
                        plot_rmse.member_file(root, exp, filt, member, t),
                        stamp, MLAT, MLON, landmask=lm, om_top=om, hfx=hfx)

    # NC wrfouts (LANDMASK only, optional six-group common mask).
    for t in ftimes:
        stamp = plot_rmse.wrf_time_name(t)
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        for exp, filt in mwr_cache.GROUPS:
            if exp in (mp.WC_EXP, mp.SC_EXP):
                continue
            for member in members:
                if member in excluded_tsk:
                    continue
                lm = np.zeros_like(MLAT)
                if t == NC_LAND_TIME and exp == "oceanAssim0Run0" and filt == "EAKF" and member == "001":
                    lm[NC_LAND_IDX] = 1.0
                write_file(
                    plot_rmse.member_file(root, exp, filt, member, t),
                    stamp, MLAT, MLON, landmask=lm)

    # Analysis files for cycles 00/03/06 (WC and SC, both filters).
    for hour in mp.CYCLE_HOURS:
        t = mp.cycle_time(hour)
        stamp = plot_rmse.wrf_time_name(t)
        t_idx = t_index[stamp] if hour > 0 else None
        for fi, filt in enumerate(mp.FILTERS):
            for mi, member in enumerate(members):
                lm = np.zeros_like(MLAT)
                nr_om_m = nr_plane("OM_TMP", MLAT, MLON)
                if hour == 0:
                    wc_val = nr_om_m + wc00_err(mi)
                    sc_prior = wc_val
                else:
                    wc_val = nr_om_m + err_om(
                        t_idx, group_index("WC", filt), mi)
                    sc_prior = nr_om_m + err_om(
                        t_idx, group_index("SC", filt), mi)
                sc_analysis = sc_prior + inc_formula(hour, fi, mi)
                write_file(
                    mp.analysis_path(root, mp.WC_EXP, filt, hour, member),
                    stamp, MLAT, MLON, landmask=lm, om_top=wc_val)
                write_file(
                    mp.analysis_path(root, mp.SC_EXP, filt, hour, member),
                    stamp, MLAT, MLON, landmask=lm, om_top=sc_analysis)

    # Prior mwr_ensmean-style cached CSVs.
    rows = {"T2": [], "TSK": []}
    for t in ftimes:
        stamp = plot_rmse.wrf_time_name(t)
        t_idx = t_index[stamp]
        masks = expected_masks(root, t, members)
        clat, clon, cpres = plot_rmse.read_nr_tc_center(plot_rmse.nr_file(root, t))
        for gi, (_, exp, filt) in enumerate(mp.GROUPS):
            for var in ("T2", "TSK"):
                excluded = mwr_cache.EXCLUSIONS[var].get(t, ())
                nm = expected_nmembers(var, t, members)
                points = int(masks["t2_base"].sum()) if var == "T2" else int(masks["common"].sum())
                rows[var].append({
                    "time": stamp, "experiment": exp, "filter": filt,
                    "center_lat": clat, "center_lon": clon,
                    "center_pressure": cpres, "n_members": nm,
                    "excluded_members": ";".join(sorted(excluded)),
                    "mean_points": float(points),
                    "rmse_k": ens_score(var, t_idx, gi),
                    "source_cycle": plot_rmse.cycle_dir_for_time(t),
                    "baseline_rmse_k": 0.0, "improvement_percent": 0.0,
                    "metric": "ensemble_mean_rmse_k",
                })
    for var in ("T2", "TSK"):
        pd.DataFrame(rows[var]).to_csv(
            ens_dir / mp.ENS_CSV_NAMES[var], index=False)
    return {"root": root, "ens_dir": ens_dir, "out_dir": out_dir}


def run_main(root: Path, ens_dir: Path, out_dir: Path,
             workers: int = 1) -> str:
    with redirect_stdout(io.StringIO()) as buf:
        mp.main(["--root", str(root), "--ens-dir", str(ens_dir),
                 "--out-dir", str(out_dir), "--workers", str(workers)])
    return buf.getvalue()


def load_cache(cache_dir: Path, t: datetime) -> dict:
    with np.load(cache_dir / mp.cache_filename(t)) as z:
        return {key: np.asarray(z[key]) for key in z.files}


def cache_meta(arrays: dict) -> dict:
    return json.loads(mwr_cache._scalar_str(arrays["metadata"]))


def expected_cycle_fields(hour: int, filt_i: int, members: list[str]) -> dict:
    t_idx = None
    if hour > 0:
        t_idx = t_idx_of(mp.cycle_time(hour))
    filt = mp.FILTERS[filt_i]
    mi_count = len(members)
    wc_means = []
    prior_means = []
    analysis_means = []
    for mi in range(mi_count):
        nr_om_m = nr_plane("OM_TMP", MLAT, MLON)
        if hour == 0:
            wc_val = nr_om_m + wc00_err(mi)
            sc_prior = wc_val
        else:
            wc_val = nr_om_m + err_om(t_idx, group_index("WC", filt), mi)
            sc_prior = nr_om_m + err_om(t_idx, group_index("SC", filt), mi)
        wc_means.append(wc_val)
        prior_means.append(sc_prior)
        analysis_means.append(sc_prior + inc_formula(hour, filt_i, mi))
    return {
        "nr": nr_plane("OM_TMP", MLAT, MLON),
        "prior": np.mean(prior_means, axis=0),
        "analysis": np.mean(analysis_means, axis=0),
        "wc_analysis": np.mean(wc_means, axis=0),
    }


class SyntheticPathwayIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root_path = Path(cls.tmp.name)
        cls._stack = contextlib.ExitStack()
        cls.addClassCleanup(cls._stack.close)
        cls._stack.enter_context(mock.patch.object(
            plot_rmse, "MEMBERS", INTEGRATION_MEMBERS))
        paths = build_fixture(cls.root_path)
        cls.root_dir = paths["root"]
        cls.ens_dir = paths["ens_dir"]
        cls.out_dir = paths["out_dir"]
        cls.first_stdout = run_main(cls.root_dir, cls.ens_dir, cls.out_dir)
        cls.fig6 = pd.read_csv(cls.out_dir / "fig6_summary.csv")
        cls.fig7 = pd.read_csv(cls.out_dir / "fig7_series.csv")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_time_boundaries_columns_and_cache_files(self):
        ftimes = mp.forecast_times()
        self.assertEqual(len(ftimes), 18)
        self.assertEqual(ftimes[0], datetime(2018, 9, 10, 0, 30))
        self.assertEqual(ftimes[-1], datetime(2018, 9, 10, 9, 0))
        times = mp.valid_times()
        self.assertEqual(len(times), 19)
        self.assertEqual(times[0], datetime(2018, 9, 10, 0, 0))
        self.assertEqual(times[-1], datetime(2018, 9, 10, 9, 0))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 0, 30)), (0, 0.5))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 3, 0)), (0, 3.0))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 3, 30)), (3, 0.5))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 6, 0)), (3, 3.0))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 6, 30)), (6, 0.5))
        self.assertEqual(mp.forecast_cycle_lead(datetime(2018, 9, 10, 9, 0)), (6, 3.0))
        self.assertEqual(mp.analysis_cycle_hour(datetime(2018, 9, 10, 0, 0)), 0)
        self.assertEqual(mp.analysis_cycle_hour(datetime(2018, 9, 10, 3, 0)), 3)
        self.assertEqual(mp.analysis_cycle_hour(datetime(2018, 9, 10, 6, 0)), 6)
        self.assertIsNone(mp.analysis_cycle_hour(datetime(2018, 9, 10, 8, 30)))

        cache_dir = self.out_dir / "cache"
        names = sorted(p.name for p in cache_dir.glob("*.npz"))
        expected_names = sorted(
            f"{t.strftime('%H%M')}.npz" for t in times)
        self.assertEqual(names, expected_names)
        self.assertEqual(
            sorted(p.name for p in self.out_dir.iterdir()),
            sorted(["cache", "fig6_00.npz", "fig6_03.npz", "fig6_06.npz",
                    "fig6_summary.csv", "fig7_series.csv"]))
        self.assertEqual(tuple(self.fig6.columns), mp.FIG6_SUMMARY_COLUMNS)
        self.assertEqual(tuple(self.fig7.columns), mp.FIG7_COLUMNS)
        self.assertEqual(set(self.fig6["cycle"]), {0, 3, 6})
        self.assertEqual(set(self.fig6["filter"]), set(mp.FILTERS))
        self.assertEqual(len(self.fig6), 6)
        self.assertEqual(set(self.fig7["cycle"]), {0, 3, 6})
        self.assertEqual(set(self.fig7["lead"]), {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0})
        self.assertEqual(set(self.fig7["coupling"]), {"WC", "SC"})
        self.assertEqual(set(self.fig7["variable"]), set(mp.VARIABLES))
        lead0 = self.fig7[self.fig7["lead"] == 0.0]
        self.assertEqual(set(lead0["variable"]), {"OM_TMP"})
        self.assertEqual(len(lead0), 3 * 2 * 2)
        self.assertEqual(len(self.fig7[ self.fig7["lead"] > 0.0]), 18 * 4 * 4)
        self.assertEqual(len(self.fig7), 300)
        for hour in (0, 3, 6):
            arrs = np.load(self.out_dir / mp.FIG6_FILENAMES[hour])
            self.assertEqual(tuple(arrs.files), mp.EXPORT_FIG6_KEYS)
            self.assertEqual(arrs["x"].ndim, 2)
            self.assertEqual(arrs["x"].shape, arrs["y"].shape)
            self.assertEqual(arrs["nr"].shape, arrs["x"].shape)
            for key in ("prior", "analysis", "increment", "gain"):
                self.assertEqual(arrs[key].shape, (2,) + arrs["x"].shape)
            arrs.close()

    def test_fig6_math_and_mask(self):
        for hour in mp.CYCLE_HOURS:
            t = mp.cycle_time(hour)
            masks = expected_masks(self.root_dir, t, INTEGRATION_MEMBERS)
            common = masks["common"]
            nr_domain = masks["nr_domain"]
            radius = masks["radius"]
            self.assertTrue(np.any(radius & ~nr_domain))  # NR land removed
            self.assertTrue(np.any(radius & ~common))
            rows_y = np.where(radius.any(axis=1))[0]
            rows_x = np.where(radius.any(axis=0))[0]
            ysl = slice(int(rows_y[0]), int(rows_y[-1]) + 1)
            xsl = slice(int(rows_x[0]), int(rows_x[-1]) + 1)
            arrs = dict(np.load(self.out_dir / mp.FIG6_FILENAMES[hour]))
            np.testing.assert_allclose(arrs["x"], masks["x"][ysl, xsl], atol=1e-9)
            np.testing.assert_allclose(arrs["y"], masks["y"][ysl, xsl], atol=1e-9)
            nr_expect = np.where(common, masks["om_on"], np.nan)[ysl, xsl]
            np.testing.assert_allclose(arrs["nr"], nr_expect, atol=1e-4, equal_nan=True)
            inside = np.isfinite(arrs["nr"])
            self.assertTrue(inside.any())
            self.assertTrue(np.isnan(arrs["prior"][:, ~inside]).all())
            self.assertTrue(np.isnan(arrs["analysis"][:, ~inside]).all())
            for fi, filt in enumerate(mp.FILTERS):
                exp_fields = expected_cycle_fields(hour, fi, INTEGRATION_MEMBERS)
                nr_full = exp_fields["nr"]
                prior_full = exp_fields["prior"]
                analysis_full = exp_fields["analysis"]
                inc_full = analysis_full - prior_full
                gain_full = (prior_full - nr_full) ** 2 - (analysis_full - nr_full) ** 2
                np.testing.assert_allclose(
                    arrs["prior"][fi],
                    np.where(common, prior_full, np.nan)[ysl, xsl],
                    atol=1e-3, equal_nan=True)
                np.testing.assert_allclose(
                    arrs["analysis"][fi],
                    np.where(common, analysis_full, np.nan)[ysl, xsl],
                    atol=1e-3, equal_nan=True)
                np.testing.assert_allclose(
                    arrs["increment"][fi],
                    np.where(common, inc_full, np.nan)[ysl, xsl],
                    atol=1e-3, equal_nan=True)
                np.testing.assert_allclose(
                    arrs["gain"][fi],
                    np.where(common, gain_full, np.nan)[ysl, xsl],
                    atol=1e-2, equal_nan=True)
                nr_d = nr_full[common]
                pr = prior_full[common]
                an = analysis_full[common]
                inc = an - pr
                gain = (pr - nr_d) ** 2 - (an - nr_d) ** 2
                aligned = 2.0 * (nr_d - pr) * inc
                row = self.fig6[(self.fig6["cycle"] == hour)
                                & (self.fig6["filter"] == filt)].iloc[0]
                self.assertEqual(int(row["npoints"]), int(common.sum()))
                self.assertAlmostEqual(row["prior_rmse"], float(np.sqrt(np.mean((pr - nr_d) ** 2))), delta=1e-3)
                self.assertAlmostEqual(row["analysis_rmse"], float(np.sqrt(np.mean((an - nr_d) ** 2))), delta=1e-3)
                self.assertAlmostEqual(row["mean_gain"], float(np.mean(gain)), delta=1e-3)
                self.assertAlmostEqual(row["mean_increment"], float(np.mean(inc)), delta=1e-3)
                self.assertAlmostEqual(row["rms_increment"], float(np.sqrt(np.mean(inc ** 2))), delta=1e-3)
                self.assertAlmostEqual(row["alignment"], float(np.mean(aligned)), delta=1e-3)
                self.assertAlmostEqual(row["penalty"], float(np.mean(inc ** 2)), delta=1e-3)
                self.assertAlmostEqual(row["improved_fraction"], float(np.mean(gain > 0)), delta=1e-6)
                self.assertAlmostEqual(
                    row["overshoot_fraction"],
                    float(np.mean((aligned > 0) & (gain < 0))), delta=1e-6)
                self.assertAlmostEqual(
                    row["mean_gain"], row["alignment"] - row["penalty"], delta=1e-4)
                # Lead-0 OM_TMP analysis RMSE for this coupling/filter.
                lead0 = self.fig7[(self.fig7["cycle"] == hour)
                                  & (self.fig7["lead"] == 0.0)
                                  & (self.fig7["coupling"] == "SC")
                                  & (self.fig7["filter"] == filt)].iloc[0]
                self.assertAlmostEqual(lead0["rmse"], row["analysis_rmse"], delta=1e-9)
                wc_rmse = float(np.sqrt(np.mean(
                    (exp_fields["wc_analysis"][common] - nr_d) ** 2)))
                lead0_wc = self.fig7[(self.fig7["cycle"] == hour)
                                     & (self.fig7["lead"] == 0.0)
                                     & (self.fig7["coupling"] == "WC")
                                     & (self.fig7["filter"] == filt)].iloc[0]
                self.assertAlmostEqual(lead0_wc["rmse"], wc_rmse, delta=1e-3)
                self.assertEqual(int(lead0_wc["npoints"]), int(common.sum()))
                self.assertEqual(int(lead0_wc["n_members"]), len(INTEGRATION_MEMBERS))
            if hour == 0:
                np.testing.assert_allclose(
                    arrs["prior"][0], arrs["prior"][1], rtol=0, atol=0,
                    equal_nan=True)

    def test_fig7_math_cached_scores_and_0830_exclusions(self):
        ftimes = mp.forecast_times()
        members = INTEGRATION_MEMBERS
        for t_idx, t in enumerate(ftimes):
            stamp = plot_rmse.wrf_time_name(t)
            masks = expected_masks(self.root_dir, t, members)
            common = masks["common"]
            t2_base = masks["t2_base"]
            nr_om = masks["om_on"]
            nr_hfx = nr_plane("HFX", MLAT, MLON)
            excluded_om = {"033", "048"} if t == INVALID_TIME else set()
            excluded_hfx = {"048"} if t == INVALID_TIME else set()
            t2_n = expected_nmembers("T2", t, members)
            tsk_n = expected_nmembers("TSK", t, members)
            for ti, (coupling, exp, filt) in enumerate(mp.GROUPS):
                gi = group_index(coupling, filt)
                # OM_TMP expected ensemble-mean RMSE
                active_om = [mi for mi, m in enumerate(members) if m not in excluded_om]
                mean_err_om = np.mean([err_om(t_idx, gi, mi) for mi in active_om], axis=0)
                expected_om = float(np.sqrt(np.mean(mean_err_om[common] ** 2)))
                active_hfx = [mi for mi, m in enumerate(members) if m not in excluded_hfx]
                mean_err_hfx = np.mean([err_hfx(t_idx, gi, mi) for mi in active_hfx], axis=0)
                expected_hfx = float(np.sqrt(np.mean(mean_err_hfx[common] ** 2)))
                sub = self.fig7[(self.fig7["lead"] > 0.0)
                                & (self.fig7["coupling"] == coupling)
                                & (self.fig7["filter"] == filt)]
                sub = sub[pd.to_datetime(
                    "2018-09-10 " + sub["cycle"].astype(str).str.zfill(2) + ":00:00")
                    + pd.to_timedelta(sub["lead"], unit="h") == pd.Timestamp(t)]
                self.assertEqual(len(sub), 4)
                by_var = {row["variable"]: row for _, row in sub.iterrows()}
                self.assertAlmostEqual(by_var["OM_TMP"]["rmse"], expected_om, delta=1e-3)
                self.assertAlmostEqual(by_var["HFX"]["rmse"], expected_hfx, delta=1e-3)
                self.assertEqual(int(by_var["OM_TMP"]["npoints"]), int(common.sum()))
                self.assertEqual(int(by_var["HFX"]["npoints"]), int(common.sum()))
                self.assertEqual(int(by_var["TSK"]["npoints"]), int(common.sum()))
                self.assertEqual(int(by_var["T2"]["npoints"]), int(t2_base.sum()))
                self.assertEqual(int(by_var["OM_TMP"]["n_members"]), len(active_om))
                self.assertEqual(int(by_var["HFX"]["n_members"]), len(active_hfx))
                self.assertEqual(int(by_var["TSK"]["n_members"]), tsk_n)
                self.assertEqual(int(by_var["T2"]["n_members"]), t2_n)
                # Exact cached T2/TSK scores from ens-dir.
                self.assertEqual(
                    float(by_var["T2"]["rmse"]),
                    float(ens_score("T2", t_idx, gi)))
                self.assertEqual(
                    float(by_var["TSK"]["rmse"]),
                    float(ens_score("TSK", t_idx, gi)))
        # 08:30 cache reports the OM_TMP rule exclusions and the inspected
        # 048 HFX exclusion; 033 is kept for HFX when finite.
        arrays = load_cache(self.out_dir / "cache", INVALID_TIME)
        meta = cache_meta(arrays)
        self.assertEqual(meta["rule_exclusions"],
                         {"OM_TMP": ["033", "048"], "HFX": []})
        self.assertEqual(meta["forecast_report"]["om_excluded"], ["033", "048"])
        self.assertEqual(meta["forecast_report"]["hfx_excluded"], ["048"])
        self.assertEqual(meta["forecast_report"]["hfx_extra_excluded"], ["048"])
        self.assertTrue(any("non-finite" in line and "048" in line
                            for line in self.first_stdout.splitlines()))
        self.assertFalse(any("033" in line and "for HFX" in line
                             for line in self.first_stdout.splitlines()))
        # 033 files exist at 08:30 and are used for HFX.
        for exp in (mp.WC_EXP, mp.SC_EXP):
            for filt in mp.FILTERS:
                self.assertTrue(plot_rmse.member_file(
                    self.root_dir, exp, filt, "033", INVALID_TIME).is_file())
        for member in ("033", "048"):
            om = _read_direct(plot_rmse.member_file(
                self.root_dir, mp.WC_EXP, "EAKF", member, INVALID_TIME),
                "OM_TMP")
            self.assertTrue(np.isnan(om).all())
        hfx_col = list(mp.VARIABLES).index("HFX")
        om_col = list(mp.VARIABLES).index("OM_TMP")
        self.assertTrue((arrays["f_nmembers"][:, hfx_col] == 2).all())
        self.assertTrue((arrays["f_nmembers"][:, om_col] == 1).all())

    def test_land_common_ocean_mask_and_nc_support(self):
        masks_0100 = expected_masks(self.root_dir, MEMBER_LAND_TIME, INTEGRATION_MEMBERS)
        self.assertFalse(masks_0100["common"][MEMBER_LAND_IDX])
        masks_0200 = expected_masks(self.root_dir, NC_LAND_TIME, INTEGRATION_MEMBERS)
        self.assertFalse(masks_0200["common"][NC_LAND_IDX])
        with tempfile.TemporaryDirectory() as tmp:
            root_copy = Path(tmp) / "root"
            shutil.copytree(self.root_dir, root_copy)
            # Without the NC files the 02:00 common mask must lose the NC land point;
            # with them it matches TSK cached mean_points.
            for p in root_copy.glob("oceanAssim0Run0/**/wrfout_d02_*"):
                p.unlink()
            arrs = load_cache(self.out_dir / "cache", NC_LAND_TIME)
            report = cache_meta(arrs)["forecast_report"]
            self.assertEqual(report["n_common_ocean"], int(masks_0200["common"].sum()))
            # Without NC files the optional NC mask paths leave the signature.
            t = NC_LAND_TIME
            sig = mp.input_signature(root_copy, t, self.ens_dir, INTEGRATION_MEMBERS)
            self.assertFalse(any("oceanAssim0Run0" in entry[0] for entry in sig))
            # Common mask at 01:00 shrinks at the member land point.
            arrs_0100 = load_cache(self.out_dir / "cache", MEMBER_LAND_TIME)
            rep_0100 = cache_meta(arrs_0100)["forecast_report"]
            self.assertEqual(rep_0100["n_common_ocean"], int(masks_0100["common"].sum()))
            self.assertLess(rep_0100["n_common_ocean"], rep_0100["n_t2_base"])

    def test_cache_reuse_invalidation_and_parallel_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            mtimes = {p.name: p.stat().st_mtime_ns
                      for p in (out_copy / "cache").glob("*.npz")}
            text = run_main(self.root_dir, self.ens_dir, out_copy, workers=1)
            self.assertEqual(text.count(": hit"), 19)
            self.assertEqual(text.count("computing"), 0)
            self.assertEqual(
                mtimes, {p.name: p.stat().st_mtime_ns
                         for p in (out_copy / "cache").glob("*.npz")})
            # Stale metadata is rejected.
            path = out_copy / "cache" / "0600.npz"
            arrs = load_cache(out_copy / "cache", datetime(2018, 9, 10, 6, 0))
            meta = cache_meta(arrs)
            meta["cache_version"] = "stale"
            arrs["metadata"] = np.array(json.dumps(meta))
            mwr_cache.save_cache_atomic(path, arrs)
            text = run_main(self.root_dir, self.ens_dir, out_copy, workers=1)
            self.assertIn("Done 2018-09-10_06:00:00", text)
            self.assertEqual(text.count(": computed"), 1)
            self.assertEqual(text.count(": hit"), 18)
            # Old 08:30 cache (pre-fix exclusion metadata) is rejected; other
            # times' caches lacking rule metadata remain reusable.
            p0830 = out_copy / "cache" / "0830.npz"
            arrs = load_cache(out_copy / "cache", INVALID_TIME)
            meta = cache_meta(arrs)
            meta.pop("rule_exclusions", None)
            meta["forecast_report"]["om_excluded"] = ["033"]
            meta["forecast_report"]["hfx_excluded"] = ["033", "048"]
            arrs["metadata"] = np.array(json.dumps(meta))
            mwr_cache.save_cache_atomic(p0830, arrs)
            p0100 = out_copy / "cache" / "0100.npz"
            arrs1 = load_cache(out_copy / "cache", MEMBER_LAND_TIME)
            meta1 = cache_meta(arrs1)
            meta1.pop("rule_exclusions", None)
            arrs1["metadata"] = np.array(json.dumps(meta1))
            mwr_cache.save_cache_atomic(p0100, arrs1)
            text = run_main(self.root_dir, self.ens_dir, out_copy, workers=1)
            self.assertEqual(text.count(": computed"), 1)
            self.assertEqual(text.count(": hit"), 18)
            self.assertIn("Done 2018-09-10_08:30:00 (18/19): computed", text)
            self.assertEqual(
                cache_meta(load_cache(out_copy / "cache", INVALID_TIME))[
                    "forecast_report"]["om_excluded"], ["033", "048"])
            # Touch one forecast member input and delete 08:30: only those two
            # times recompute (parallel workers=2).
            target = plot_rmse.member_file(
                self.root_dir, mp.WC_EXP, "EAKF", "001", MEMBER_LAND_TIME)
            old_mtime = target.stat().st_mtime_ns
            target.touch()
            try:
                (out_copy / "cache" / "0830.npz").unlink()
                text = run_main(self.root_dir, self.ens_dir, out_copy, workers=2)
                self.assertEqual(text.count(": computed"), 2)
                self.assertEqual(text.count(": hit"), 17)
                self.assertIn("Done 2018-09-10_01:00:00 (3/19): computed", text)
            finally:
                import os
                os.utime(target, ns=(old_mtime, old_mtime))
            # Changing ens-dir cached score invalidates caches and changes output verbatim.
            ens_copy = Path(tmp) / "ens"
            shutil.copytree(self.ens_dir, ens_copy)
            t2_path = ens_copy / mp.ENS_CSV_NAMES["T2"]
            t2_df = pd.read_csv(t2_path, dtype={"time": str, "experiment": str, "filter": str})
            new_val = 99.123456789
            mask = ((t2_df["time"] == "2018-09-10_00:30:00")
                    & (t2_df["experiment"] == mp.WC_EXP)
                    & (t2_df["filter"] == "EAKF"))
            t2_df.loc[mask, "rmse_k"] = new_val
            t2_df.to_csv(t2_path, index=False)
            out2 = Path(tmp) / "out2"
            run_main(self.root_dir, ens_copy, out2, workers=2)
            f7 = pd.read_csv(out2 / "fig7_series.csv")
            row = f7[(f7["cycle"] == 0) & (f7["lead"] == 0.5)
                     & (f7["coupling"] == "WC") & (f7["filter"] == "EAKF")
                     & (f7["variable"] == "T2")].iloc[0]
            self.assertEqual(float(row["rmse"]), float(new_val))

    def test_validation_errors_wc_coords_times_units_points_nonfinite(self):
        members = INTEGRATION_MEMBERS
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            shutil.copytree(self.root_dir, root)
            ens = base / "ens"
            shutil.copytree(self.ens_dir, ens)
            cache = base / "cache"
            scores_t = mp.load_ens_scores(ens, [MEMBER_LAND_TIME], mp.GROUPS)[
                plot_rmse.wrf_time_name(MEMBER_LAND_TIME)]

            # (a) WC analysis differs from preceding WC prior at 03 UTC.
            t03 = mp.cycle_time(3)
            p = mp.analysis_path(root, mp.WC_EXP, "EAKF", 3, "001")
            om = _read_direct(p, "OM_TMP")
            write_file(p, plot_rmse.wrf_time_name(t03), MLAT, MLON,
                       landmask=np.zeros_like(MLAT), om_top=om + 0.1)
            scores03 = mp.load_ens_scores(ens, [t03], mp.GROUPS)[
                plot_rmse.wrf_time_name(t03)]
            with self.assertRaisesRegex(ValueError, "WC analysis vs preceding WC prior"):
                mp.process_time(root, t03, ens, cache, members, scores03)
            # restore
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (b) 00 UTC WC EAKF vs QCF analysis mismatch.
            t00 = mp.cycle_time(0)
            p = mp.analysis_path(root, mp.WC_EXP, "QCF_RHF", 0, "001")
            om = _read_direct(p, "OM_TMP")
            write_file(p, plot_rmse.wrf_time_name(t00), MLAT, MLON,
                       landmask=np.zeros_like(MLAT), om_top=om + 0.2)
            with self.assertRaisesRegex(ValueError, "WC analysis OM_TMP between EAKF and QCF_RHF"):
                mp.process_time(root, t00, ens, cache, members, {})
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (c) non-finite OM_TMP on common ocean mask at forecast time.
            p = plot_rmse.member_file(root, mp.WC_EXP, "EAKF", "001", MEMBER_LAND_TIME)
            _, _, fields = mp.read_fields_from_path(
                p, plot_rmse.wrf_time_name(MEMBER_LAND_TIME), ["OM_TMP"])
            om = fields["OM_TMP"].copy()
            om[8, 9] = np.nan
            write_file(p, plot_rmse.wrf_time_name(MEMBER_LAND_TIME), MLAT, MLON,
                       landmask=np.zeros_like(MLAT), om_top=om,
                       hfx=_read_direct(p, "HFX"))
            with self.assertRaisesRegex(ValueError, "[Nn]on-finite OM_TMP"):
                mp.process_time(root, MEMBER_LAND_TIME, ens, cache, members, scores_t)
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (d) bad units.
            p = plot_rmse.member_file(root, mp.WC_EXP, "EAKF", "001", MEMBER_LAND_TIME)
            om = _read_direct(p, "OM_TMP")
            hfx = _read_direct(p, "HFX")
            write_file(p, plot_rmse.wrf_time_name(MEMBER_LAND_TIME), MLAT, MLON,
                       landmask=np.zeros_like(MLAT), om_top=om, hfx=hfx,
                       om_units="degC")
            with self.assertRaisesRegex(ValueError, "unsupported OM_TMP units"):
                mp.process_time(root, MEMBER_LAND_TIME, ens, cache, members, scores_t)
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (e) wrong Times stamp.
            p = plot_rmse.member_file(root, mp.WC_EXP, "EAKF", "001", MEMBER_LAND_TIME)
            om = _read_direct(p, "OM_TMP")
            hfx = _read_direct(p, "HFX")
            write_file(p, plot_rmse.wrf_time_name(MEMBER_LAND_TIME), MLAT, MLON,
                       landmask=np.zeros_like(MLAT), om_top=om, hfx=hfx,
                       times_value="2018-09-10_01:30:00")
            with self.assertRaisesRegex(ValueError, "Times mismatch"):
                mp.process_time(root, MEMBER_LAND_TIME, ens, cache, members, scores_t)
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (f) coordinate mismatch.
            p = plot_rmse.member_file(root, mp.WC_EXP, "EAKF", "001", MEMBER_LAND_TIME)
            om = _read_direct(p, "OM_TMP")
            hfx = _read_direct(p, "HFX")
            write_file(p, plot_rmse.wrf_time_name(MEMBER_LAND_TIME),
                       MLAT + 0.01, MLON, landmask=np.zeros_like(MLAT),
                       om_top=om, hfx=hfx)
            with self.assertRaisesRegex(ValueError, "Geometry mismatch"):
                mp.process_time(root, MEMBER_LAND_TIME, ens, cache, members, scores_t)
            shutil.rmtree(root)
            shutil.copytree(self.root_dir, root)

            # (g) cached TSK mean_points mismatch vs common ocean mask.
            tsk_csv = ens / mp.ENS_CSV_NAMES["TSK"]
            df = pd.read_csv(tsk_csv, dtype={"time": str, "experiment": str, "filter": str})
            stamp = plot_rmse.wrf_time_name(MEMBER_LAND_TIME)
            sub = df["time"] == stamp
            df.loc[sub, "mean_points"] = pd.to_numeric(df.loc[sub, "mean_points"]) + 1.0
            df.to_csv(tsk_csv, index=False)
            scores_t = mp.load_ens_scores(ens, [MEMBER_LAND_TIME], mp.GROUPS)[
                plot_rmse.wrf_time_name(MEMBER_LAND_TIME)]
            with self.assertRaisesRegex(ValueError, "common ocean mask"):
                mp.process_time(root, MEMBER_LAND_TIME, ens, cache, members, scores_t)

    def test_no_full_3d_reads(self):
        class FakeVar:
            def __init__(self, shape, dims):
                self.shape = shape
                self.dimensions = dims
                self.keys = []

            def __getitem__(self, key):
                self.keys.append(key)
                if isinstance(key, tuple):
                    return np.zeros(self.shape[2:], dtype=np.float64)
                return np.zeros(self.shape[1:], dtype=np.float64)

        class FakeNC:
            def __init__(self):
                self.variables = {
                    "OM_TMP": FakeVar((1, OCEAN_LAYERS, 4, 5),
                                      ("Time", "ocean_layer_stag",
                                       "south_north", "west_east")),
                    "HFX": FakeVar((1, 4, 5), ("Time", "south_north", "west_east")),
                }

        fake = FakeNC()
        om = mp._read_2d_slice(fake, Path("x"), "OM_TMP")
        self.assertEqual(om.shape, (4, 5))
        self.assertEqual(fake.variables["OM_TMP"].keys, [(0, 0)])
        hfx = mp._read_2d_slice(fake, Path("x"), "HFX")
        self.assertEqual(hfx.shape, (4, 5))
        self.assertEqual(fake.variables["HFX"].keys, [0])


if __name__ == "__main__":
    unittest.main()
