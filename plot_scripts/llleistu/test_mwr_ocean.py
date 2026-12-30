#!/usr/bin/env python3
"""Synthetic tests for mwr_ocean (common ocean mask TSK workflow)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_ocean
import plot_mwr
import plot_rmse

CLAT, CLON = 20.0, 120.0
NR_LAT, NR_LON = np.meshgrid(
    np.arange(18.0, 22.001, 0.25), np.arange(118.0, 122.001, 0.25), indexing="ij")
_MEMBER_OFF = np.arange(-24, 25) * 0.0625
MLAT, MLON = np.meshgrid(CLAT + _MEMBER_OFF, CLON + _MEMBER_OFF, indexing="ij")
FULL_TIMES = mwr_cache.expected_times()
INTEGRATION_TIMES = (
    datetime(2018, 9, 10, 3, 0),
    datetime(2018, 9, 10, 6, 0),
    datetime(2018, 9, 10, 8, 30),
    datetime(2018, 9, 10, 9, 0),
)
INTEGRATION_MEMBERS = ["033", "034", "048", "049"]
MEMBER_LAND_IDX = (24, 28)  # 06:00, only oceanAssim0Run0/EAKF member 034
NR_LAND_IDX = (8, 10)      # 08:30, NR vertex at lat=20.0, lon=120.5
NR_LAND_TIME = datetime(2018, 9, 10, 8, 30)
MEMBER_LAND_TIME = datetime(2018, 9, 10, 6, 0)


def nr_field(var: str, lat: np.ndarray = NR_LAT, lon: np.ndarray = NR_LON) -> np.ndarray:
    if var == "T2":
        return 300.0 + 1.5 * (lat - CLAT) + 2.5 * (lon - CLON)
    return 295.0 - 0.8 * (lat - CLAT) + 1.2 * (lon - CLON)


def error_field(var: str, gi: int, mi: int, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    x, y = mwr_cache.relative_km(lat, lon, CLAT, CLON)
    if var == "T2":
        bias = 0.8 + 0.25 * gi + 0.15 * mi
        return bias + 0.01 * y + 0.02 * x
    bias = 0.4 + 0.12 * gi + 0.07 * mi
    return bias - 0.015 * y + 0.008 * x


def write_nc(path: Path, lat: np.ndarray, lon: np.ndarray,
             t2: np.ndarray | None, tsk: np.ndarray,
             landmask: np.ndarray, psfc: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("south_north", lat.shape[0])
        nc.createDimension("west_east", lat.shape[1])
        for name, arr in (("XLAT", lat), ("XLONG", lon)):
            nc.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = arr
        if t2 is not None:
            nc.createVariable("T2", "f4", ("Time", "south_north", "west_east"))[0] = t2
        nc.createVariable("TSK", "f4", ("Time", "south_north", "west_east"))[0] = tsk
        nc.createVariable("LANDMASK", "f4", ("Time", "south_north", "west_east"))[0] = landmask
        if psfc is not None:
            nc.createVariable("PSFC", "f4", ("Time", "south_north", "west_east"))[0] = psfc


def hash_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patched_plot_mwr_times():
    hours = np.array([
        (t - plot_rmse.BASE_TIME).total_seconds() / 3600.0 for t in INTEGRATION_TIMES
    ])
    time_strs = tuple(plot_rmse.wrf_time_name(t) for t in INTEGRATION_TIMES)
    edges = np.linspace(0.25, 9.25, len(INTEGRATION_TIMES) + 1)
    orig_comp = plot_mwr.composite_map_reduction

    def comp(maps_by_time, pairs, min_valid=None):
        return orig_comp(maps_by_time, pairs, min_valid=2)

    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(
        plot_mwr, "EXPECTED_TIMES", tuple(INTEGRATION_TIMES)))
    stack.enter_context(mock.patch.object(
        plot_mwr, "EXPECTED_TIME_STRS", time_strs))
    stack.enter_context(mock.patch.object(plot_mwr, "TIME_HOURS", hours))
    stack.enter_context(mock.patch.object(
        plot_mwr, "N_TIMES", len(INTEGRATION_TIMES)))
    stack.enter_context(mock.patch.object(plot_mwr, "TIME_EDGES_HOUR", edges))
    stack.enter_context(mock.patch.object(
        plot_mwr, "composite_map_reduction", comp))
    return stack


class SyntheticOceanIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.root_dir = cls.root / "root"
        cls.csv_dir = cls.root / "csv"
        cls.old_cache_dir = cls.root / "old_cache"
        cls.out_dir = cls.root / "out"
        cls.csv_dir.mkdir(parents=True)

        cls._stack = contextlib.ExitStack()
        cls.addClassCleanup(cls._stack.close)
        cls._stack.enter_context(mock.patch.object(
            plot_rmse, "MEMBERS", INTEGRATION_MEMBERS))
        cls._stack.enter_context(mock.patch.object(
            mwr_cache, "expected_times", return_value=INTEGRATION_TIMES))
        cls._stack.enter_context(patched_plot_mwr_times())
        cls._write_synthetic_inputs()
        cls._write_old_csvs()
        with redirect_stdout(io.StringIO()):
            mwr_cache.main([
                "--root", str(cls.root_dir), "--csv-dir", str(cls.csv_dir),
                "--cache-dir", str(cls.old_cache_dir), "--workers", "1",
            ])
        cls.old_t2_hash = hash_file(cls.csv_dir / "t2_rmse_timeseries.csv")
        cls.old_tsk_hash = hash_file(cls.csv_dir / "tsk_rmse_timeseries.csv")
        cls.old_cache_hashes = {
            p.name: hash_file(p) for p in sorted(cls.old_cache_dir.glob("*.npz"))
        }
        cls.old_tsk_df = pd.read_csv(
            cls.csv_dir / "tsk_rmse_timeseries.csv",
            dtype={"time": str, "experiment": str, "filter": str,
                   "excluded_members": str, "source_cycle": str},
            keep_default_na=False)
        with mock.patch.object(
                plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
            with redirect_stdout(io.StringIO()) as out:
                mwr_ocean.main([
                    "--root", str(cls.root_dir), "--csv-dir", str(cls.csv_dir),
                    "--old-cache-dir", str(cls.old_cache_dir),
                    "--out-dir", str(cls.out_dir), "--workers", "1",
                ])
        cls.first_run_output = out.getvalue()
        cls.first_run_calls = [
            (Path(call.args[0]), tuple(call.args[1]))
            for call in rf.call_args_list
        ]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def _write_synthetic_inputs(cls):
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        nr_land = np.zeros_like(NR_LAT)
        nr_land[NR_LAND_IDX] = 1.0
        for t in INTEGRATION_TIMES:
            excluded_by_var = {
                var: set(mwr_cache.EXCLUSIONS[var].get(t, ()))
                for var in mwr_cache.VARIABLES
            }
            write_nc(
                plot_rmse.nr_file(cls.root_dir, t), NR_LAT, NR_LON,
                nr_field("T2"), nr_field("TSK"),
                nr_land if t == NR_LAND_TIME else np.zeros_like(NR_LAT),
                psfc=psfc)
            for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
                for mi, member in enumerate(INTEGRATION_MEMBERS):
                    active = [var for var in mwr_cache.VARIABLES
                              if member not in excluded_by_var[var]]
                    if not active:
                        continue
                    land = np.zeros_like(MLAT)
                    if (t == MEMBER_LAND_TIME and gi == 0 and member == "034"):
                        land[MEMBER_LAND_IDX] = 1.0
                    e_t2 = error_field("T2", gi, mi, MLAT, MLON)
                    e_tsk = error_field("TSK", gi, mi, MLAT, MLON)
                    write_nc(
                        plot_rmse.member_file(cls.root_dir, exp, filt, member, t),
                        MLAT, MLON,
                        nr_field("T2", MLAT, MLON) + e_t2 if "T2" in active else None,
                        nr_field("TSK", MLAT, MLON) + e_tsk,
                        land,
                    )

    @classmethod
    def _write_old_csvs(cls):
        records = {var: [] for var in mwr_cache.VARIABLES}
        for var in mwr_cache.VARIABLES:
            for t in INTEGRATION_TIMES:
                excluded = mwr_cache.EXCLUSIONS[var].get(t, ())
                res = plot_rmse.evaluate_time_variables(
                    cls.root_dir, t, (var,), excluded)
                records[var].extend(res[var])
        for var in mwr_cache.VARIABLES:
            pd.DataFrame.from_records(records[var]).to_csv(
                cls.csv_dir / f"{var.lower()}_rmse_timeseries.csv", index=False)

    def _load_cache(self, cache_dir: Path, t: datetime) -> dict:
        path = Path(cache_dir) / f"{t.strftime('%H%M')}.npz"
        with np.load(path, allow_pickle=False) as z:
            return {key: np.asarray(z[key]) for key in mwr_cache.CACHE_KEYS}

    def _expected_nr_ocean(self, t: datetime):
        nrf = plot_rmse.nr_file(self.root_dir, t)
        nr_lats, nr_lons, fields = plot_rmse.read_fields(nrf, ["TSK", "LANDMASK"])
        sel = plot_rmse.latlon_distance_km(
            nr_lats, nr_lons, CLAT, CLON) <= plot_rmse.NR_BUFFER_KM
        pts = np.column_stack((nr_lons[sel], nr_lats[sel]))
        vals = np.asarray(fields["TSK"], dtype=float)[sel]
        ok = np.isfinite(pts).all(axis=1) & np.isfinite(vals)
        land = np.asarray(fields["LANDMASK"], dtype=float)[sel]
        flag = np.where(np.isfinite(land) & (land == 0.0), 0.0, 1.0)
        interp = LinearNDInterpolator(
            pts[ok], np.column_stack((vals[ok], flag[ok])), fill_value=np.nan)
        res = np.asarray(interp(MLON, MLAT), dtype=float)
        tsk_on = res[..., 0]
        land_on = res[..., 1]
        orig_interp = plot_rmse._nr_interpolator(
            nr_lats, nr_lons, fields["TSK"], CLAT, CLON, "TSK", nrf)
        orig_on = np.asarray(orig_interp(MLON, MLAT), dtype=float)
        nr_ocean = (np.isfinite(tsk_on) & np.isfinite(land_on)
                    & (land_on <= mwr_ocean.LAND_EPS))
        return tsk_on, land_on, orig_on, nr_ocean

    def _expected_common_mask(self, t: datetime):
        tsk_on, land_on, orig_on, nr_ocean = self._expected_nr_ocean(t)
        dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
        original = (dist <= plot_rmse.INNER_RADIUS_KM) & np.isfinite(orig_on)
        common = original & nr_ocean
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        active = [m for m in INTEGRATION_MEMBERS if m not in excluded_tsk]
        for exp, filt in mwr_cache.GROUPS:
            for member in active:
                path = plot_rmse.member_file(self.root_dir, exp, filt, member, t)
                with Dataset(path) as nc:
                    lm = np.ma.asarray(nc.variables["LANDMASK"][0], dtype=float)
                lm = np.asarray(np.ma.filled(lm, np.nan), dtype=float)
                common &= np.isfinite(lm) & (lm == 0.0)
        return common, original, tsk_on, land_on, orig_on, nr_ocean

    def _expected_tsk_rows(self, t: datetime, common_mask: np.ndarray):
        nrf = plot_rmse.nr_file(self.root_dir, t)
        nr_lats, nr_lons, nr_fields = plot_rmse.read_fields(nrf, ["TSK"])
        interp = plot_rmse._nr_interpolator(
            nr_lats, nr_lons, nr_fields["TSK"], CLAT, CLON, "TSK", nrf)
        nr_on = np.asarray(interp(MLON, MLAT), dtype=float)
        dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
        ring_idx = mwr_cache.ring_indices(dist)
        x_native, y_native = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)
        orig = dist <= plot_rmse.INNER_RADIUS_KM
        x_orig = x_native[orig]
        y_orig = y_native[orig]
        common_in_orig = common_mask[orig]
        n_orig = int(orig.sum())
        obs = nr_on[common_mask]
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        active = [(mi, m) for mi, m in enumerate(INTEGRATION_MEMBERS)
                  if m not in excluded_tsk]
        member_rmse = np.full(len(mwr_cache.GROUPS), np.nan)
        radial = np.full((len(mwr_cache.GROUPS), mwr_cache.N_RINGS), np.nan)
        metrics = np.full((len(mwr_cache.GROUPS), 3), np.nan)
        maps = np.full((len(mwr_cache.GROUPS),) + mwr_cache._MAP_X.shape, np.nan)
        for gi in range(len(mwr_cache.GROUPS)):
            rmses = []
            stack = []
            rsum = np.zeros(mwr_cache.N_RINGS)
            rcount = np.zeros(mwr_cache.N_RINGS, dtype=int)
            for mi, _ in active:
                vals = nr_field("TSK", MLAT, MLON) + error_field("TSK", gi, mi, MLAT, MLON)
                rmses.append(plot_rmse.spatial_rmse(vals, nr_on, common_mask))
                stack.append(vals[common_mask])
                for k in range(mwr_cache.N_RINGS):
                    rmask = common_mask & (ring_idx == k)
                    if np.any(rmask):
                        rv = plot_rmse.spatial_rmse(vals, nr_on, rmask)
                        if np.isfinite(rv):
                            rsum[k] += rv
                            rcount[k] += 1
            member_rmse[gi] = float(np.mean(rmses))
            radial[gi] = np.where(rcount > 0, rsum / np.maximum(rcount, 1), np.nan)
            stack = np.asarray(stack)
            finite = np.all(np.isfinite(stack), axis=0)
            metrics[gi] = mwr_cache.ensemble_metrics(stack[:, finite], obs[finite])
            avg_sq = np.mean((stack - obs) ** 2, axis=0)
            sq_full = np.full(n_orig, np.nan)
            sq_full[common_in_orig] = avg_sq
            maps[gi] = mwr_cache._interp_squared_error(x_orig, y_orig, sq_full)
        return member_rmse, radial, metrics, maps

    def test_outputs_audit_reuse_t2_and_new_csv_formula(self):
        out = self.out_dir
        pngs = sorted(p.name for p in out.glob("*.png"))
        pdfs = sorted(p.name for p in out.glob("*.pdf"))
        expected_stems = [
            "fig1_contributions", "fig2_radius_time", "fig3_ensemble",
            "fig4_spatial", "tsk_rmse_absolute", "tsk_rmse_relative",
        ]
        self.assertEqual(pngs, [s + ".png" for s in expected_stems])
        self.assertEqual(pdfs, [s + ".pdf" for s in expected_stems])
        for path in list(out.glob("*.png")) + list(out.glob("*.pdf")):
            data = path.read_bytes()
            self.assertGreater(len(data), 1000, msg=path.name)
            if path.suffix == ".png":
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            else:
                self.assertEqual(data[:4], b"%PDF")
        self.assertEqual(
            sorted(p.name for p in out.glob("*.csv")),
            ["fig1_contributions.csv", "fig2_radius_time.csv",
             "fig3_ensemble.csv", "fig4_spatial_summary.csv",
             "mask_audit.csv", "t2_rmse_timeseries.csv",
             "tsk_rmse_timeseries.csv"])
        self.assertEqual(
            sorted(p.name for p in out.glob("*.npz")),
            ["fig4_spatial_composites.npz"])
        self.assertEqual(
            sorted(p.name for p in (out / "cache").glob("*.npz")),
            ["0300.npz", "0600.npz", "0830.npz", "0900.npz"])

        # Inputs untouched and T2 CSV byte-identical.
        self.assertEqual(hash_file(self.csv_dir / "t2_rmse_timeseries.csv"),
                         self.old_t2_hash)
        self.assertEqual(hash_file(self.csv_dir / "tsk_rmse_timeseries.csv"),
                         self.old_tsk_hash)
        self.assertEqual(hash_file(out / "t2_rmse_timeseries.csv"), self.old_t2_hash)
        self.assertEqual(
            {p.name: hash_file(p) for p in sorted(self.old_cache_dir.glob("*.npz"))},
            self.old_cache_hashes)

        # Audit rows and modes; original footprint count vs CSV mean_points.
        audit = pd.read_csv(out / "mask_audit.csv")
        self.assertEqual(list(audit.columns), list(mwr_ocean.AUDIT_COLUMNS))
        audit_by_time = audit.set_index("time")
        modes = {
            "2018-09-10_03:00:00": "reuse",
            "2018-09-10_06:00:00": "recompute",
            "2018-09-10_08:30:00": "recompute",
            "2018-09-10_09:00:00": "reuse",
        }
        for tname, mode in modes.items():
            row = audit_by_time.loc[tname]
            self.assertEqual(row["mode"], mode)
            self.assertEqual(int(row["removed"]),
                             int(row["n_original"]) - int(row["n_common"]))
            if mode == "reuse":
                self.assertEqual(int(row["removed"]), 0)
                self.assertEqual(int(row["n_common"]), int(row["n_original"]))

        # T2 arrays copied exactly; reuse TSK rows copied exactly.
        for t in INTEGRATION_TIMES:
            old = self._load_cache(self.old_cache_dir, t)
            new = self._load_cache(out / "cache", t)
            for key in ("metrics", "radial", "maps", "member_rmse"):
                np.testing.assert_array_equal(new[key][0], old[key][0])
            if modes[plot_rmse.wrf_time_name(t)] == "reuse":
                for key in ("metrics", "radial", "maps", "member_rmse"):
                    np.testing.assert_array_equal(new[key][1], old[key][1])

        # New TSK CSV: original columns/order, updated fields, T2 row set intact.
        new_tsk = pd.read_csv(
            out / "tsk_rmse_timeseries.csv",
            dtype={"time": str, "experiment": str, "filter": str,
                   "excluded_members": str})
        self.assertEqual(list(new_tsk.columns), list(self.old_tsk_df.columns))
        self.assertEqual(len(new_tsk), len(self.old_tsk_df))
        base_exp, base_filt = plot_rmse.BASELINE
        for t in INTEGRATION_TIMES:
            tname = plot_rmse.wrf_time_name(t)
            cache = self._load_cache(out / "cache", t)
            audit_row = audit_by_time.loc[tname]
            sub = new_tsk[new_tsk["time"] == tname]
            base_val = float(sub[(sub["experiment"] == base_exp)
                                 & (sub["filter"] == base_filt)]["rmse_k"].iloc[0])
            for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
                row = sub[(sub["experiment"] == exp) & (sub["filter"] == filt)].iloc[0]
                self.assertEqual(float(row["mean_points"]),
                                 float(audit_row["n_common"]))
                self.assertAlmostEqual(float(row["rmse_k"]),
                                       float(cache["member_rmse"][1, gi]), places=12)
                self.assertAlmostEqual(float(row["baseline_rmse_k"]), base_val, places=12)
                expect = ((base_val - float(row["rmse_k"])) / base_val * 100.0
                          if base_val != 0.0 else np.nan)
                self.assertAlmostEqual(float(row["improvement_percent"]), expect, places=10)
            if t == NR_LAND_TIME:
                self.assertTrue((sub["n_members"] == 3).all())
                self.assertTrue((sub["excluded_members"] == "033").all())
        old_t2 = pd.read_csv(
            self.csv_dir / "t2_rmse_timeseries.csv",
            dtype={"time": str, "excluded_members": str})
        sub_t2 = old_t2[old_t2["time"] == "2018-09-10_08:30:00"]
        self.assertTrue((sub_t2["n_members"] == 2).all())
        self.assertTrue((sub_t2["excluded_members"] == "033;048").all())

        # MWR figures/tables marked TSK (ocean); 16/18 coverage constant kept.
        fig1 = pd.read_csv(out / "fig1_contributions.csv")
        self.assertEqual(set(fig1["variable"]), {"T2", "TSK (ocean)"})
        fig2 = pd.read_csv(out / "fig2_radius_time.csv")
        self.assertEqual(set(fig2["variable"]), {"T2", "TSK (ocean)"})
        fig3 = pd.read_csv(out / "fig3_ensemble.csv")
        self.assertEqual(set(fig3["variable"]), {"T2", "TSK (ocean)"})
        fig4 = pd.read_csv(out / "fig4_spatial_summary.csv")
        self.assertEqual(set(fig4["variable"]), {"T2", "TSK (ocean)"})
        self.assertTrue((fig4["min_valid_times_required"] == 16).all())
        self.assertEqual(plot_mwr.MIN_VALID_TIMES, 16)
        with np.load(out / "fig4_spatial_composites.npz", allow_pickle=False) as z:
            self.assertEqual(list(z["variables"]), ["T2", "TSK (ocean)"])
            self.assertEqual(int(z["min_valid_times"]), 16)

    def test_member_land_affects_all_groups_and_no_map_hole_fill(self):
        t = MEMBER_LAND_TIME
        common, original, _, _, _, _ = self._expected_common_mask(t)
        expected_common = original.copy()
        self.assertTrue(original[MEMBER_LAND_IDX])
        expected_common[MEMBER_LAND_IDX] = False
        np.testing.assert_array_equal(common, expected_common)
        audit = pd.read_csv(self.out_dir / "mask_audit.csv").set_index("time")
        row = audit.loc[plot_rmse.wrf_time_name(t)]
        self.assertEqual(int(row["n_original"]), int(original.sum()))
        self.assertEqual(int(row["n_common"]), int(expected_common.sum()))
        self.assertEqual(int(row["removed"]), 1)
        self.assertEqual(row["mode"], "recompute")

        member_rmse, radial, metrics, maps = self._expected_tsk_rows(t, common)
        cache = self._load_cache(self.out_dir / "cache", t)
        old = self._load_cache(self.old_cache_dir, t)
        np.testing.assert_allclose(
            cache["member_rmse"][1], member_rmse, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            cache["radial"][1], radial, rtol=1e-5, atol=1e-4, equal_nan=True)
        np.testing.assert_allclose(
            cache["metrics"][1], metrics, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            cache["maps"][1], maps, rtol=1e-5, atol=5e-4, equal_nan=True)
        self.assertFalse(np.allclose(cache["member_rmse"][1], old["member_rmse"][1]))
        # All groups share the same common mask (member land in group 0 affects all).
        for gi in range(len(mwr_cache.GROUPS)):
            self.assertTrue(np.isnan(cache["maps"][1, gi, 50, 59]))

        # Dropping excluded points (what a hole-filling implementation would do)
        # yields a finite map at the land point; the cached map must stay NaN.
        x_native, y_native = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)
        x_ex = x_native[MEMBER_LAND_IDX]
        y_ex = y_native[MEMBER_LAND_IDX]
        iy = int(np.argmin(np.abs(mwr_cache.MAP_AXIS_KM - y_ex)))
        ix = int(np.argmin(np.abs(mwr_cache.MAP_AXIS_KM - x_ex)))
        nrf = plot_rmse.nr_file(self.root_dir, t)
        nr_lats, nr_lons, nr_fields = plot_rmse.read_fields(nrf, ["TSK"])
        interp = plot_rmse._nr_interpolator(
            nr_lats, nr_lons, nr_fields["TSK"], CLAT, CLON, "TSK", nrf)
        nr_on = np.asarray(interp(MLON, MLAT), dtype=float)
        stack = np.stack([
            (nr_field("TSK", MLAT, MLON)
             + error_field("TSK", 1, mi, MLAT, MLON))[common]
            for mi in range(len(INTEGRATION_MEMBERS))
        ])
        avg_sq = np.mean((stack - nr_on[common]) ** 2, axis=0)
        naive = mwr_cache._interp_squared_error(
            x_native[common], y_native[common], avg_sq)
        self.assertTrue(np.isfinite(naive[iy, ix]))
        for gi in range(len(mwr_cache.GROUPS)):
            self.assertTrue(np.isnan(cache["maps"][1, gi, iy, ix]))

    def test_coastal_mixed_nr_land_triangles(self):
        t = NR_LAND_TIME
        common, original, tsk_on, land_on, orig_on, nr_ocean = (
            self._expected_common_mask(t))
        np.testing.assert_allclose(tsk_on, orig_on, rtol=1e-6, atol=1e-6,
                                   equal_nan=True)
        mixed = original & (land_on > 1e-6)
        self.assertTrue(mixed.any(), "synthetic NR land must create mixed triangles")
        self.assertFalse(np.any(mixed & common))
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        active = [m for m in INTEGRATION_MEMBERS if m not in excluded_tsk]
        self.assertIn("048", active)
        self.assertNotIn("033", active)
        for exp, filt in mwr_cache.GROUPS:
            for member in active:
                path = plot_rmse.member_file(self.root_dir, exp, filt, member, t)
                with Dataset(path) as nc:
                    lm = np.ma.asarray(nc.variables["LANDMASK"][0], dtype=float)
                self.assertTrue(np.all(np.asarray(lm) == 0.0))
        # Excluded points include coast-only exclusions (all member masks water).
        coast_only = original & nr_ocean & ~common
        self.assertFalse(np.any(coast_only))
        self.assertTrue(np.all(common == (original & nr_ocean)))
        audit = pd.read_csv(self.out_dir / "mask_audit.csv").set_index("time")
        row = audit.loc[plot_rmse.wrf_time_name(t)]
        self.assertEqual(int(row["n_original"]), int(original.sum()))
        self.assertEqual(int(row["n_common"]), int(common.sum()))
        self.assertEqual(int(row["removed"]), int(original.sum() - common.sum()))
        self.assertEqual(row["mode"], "recompute")

        member_rmse, radial, metrics, maps = self._expected_tsk_rows(t, common)
        cache = self._load_cache(self.out_dir / "cache", t)
        old = self._load_cache(self.old_cache_dir, t)
        np.testing.assert_allclose(
            cache["member_rmse"][1], member_rmse, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            cache["radial"][1], radial, rtol=1e-5, atol=1e-4, equal_nan=True)
        np.testing.assert_allclose(
            cache["metrics"][1], metrics, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            cache["maps"][1], maps, rtol=1e-5, atol=5e-4, equal_nan=True)
        self.assertFalse(np.allclose(cache["member_rmse"][1], old["member_rmse"][1]))

    def test_no_t2_reads_reuse_skips_member_tsk_prior_and_exclusions(self):
        calls = self.first_run_calls
        self.assertTrue(calls)
        for _, variables in calls:
            self.assertNotIn("T2", variables)
        for path, variables in calls:
            self.assertTrue(set(variables) <= {"TSK", "LANDMASK"}, msg=str(path))
        for t, expected_cycle in (
                (datetime(2018, 9, 10, 3, 0), "10_00_00"),
                (datetime(2018, 9, 10, 6, 0), "10_03_00"),
                (datetime(2018, 9, 10, 8, 30), "10_06_00"),
                (datetime(2018, 9, 10, 9, 0), "10_06_00")):
            self.assertEqual(plot_rmse.cycle_dir_for_time(t), expected_cycle)
            tname = plot_rmse.wrf_time_name(t)
            member_calls = [
                (p, v) for p, v in calls
                if p.name == f"wrfout_d02_{tname}" and "NR_wrfout" not in p.parts
            ]
            self.assertTrue(member_calls, msg=tname)
            for path, _ in member_calls:
                self.assertIn(expected_cycle, path.parts)
        for t in (datetime(2018, 9, 10, 3, 0), datetime(2018, 9, 10, 9, 0)):
            tname = plot_rmse.wrf_time_name(t)
            for path, variables in calls:
                if path.name == f"wrfout_d02_{tname}" and "NR_wrfout" not in path.parts:
                    self.assertNotIn("TSK", variables, msg=f"{tname} {path}")
        at_0830 = [(p, v) for p, v in calls
                   if p.name == f"wrfout_d02_{plot_rmse.wrf_time_name(NR_LAND_TIME)}"
                   and "NR_wrfout" not in p.parts]
        self.assertTrue(at_0830)
        self.assertFalse(any("/033/" in str(p) for p, _ in at_0830))
        self.assertTrue(any("/048/" in str(p) and "TSK" in v for p, v in at_0830))
        self.assertTrue((self.out_dir / "tsk_rmse_timeseries.csv").is_file())

    def test_tsk_plot_series_png_pdf_and_ocean_label(self):
        df = pd.read_csv(self.out_dir / "tsk_rmse_timeseries.csv",
                         dtype={"time": str, "experiment": str, "filter": str})
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with mock.patch.object(
                    plot_rmse, "plot_series", wraps=plot_rmse.plot_series) as spy:
                paths = mwr_ocean._write_tsk_plots(df, tmp_dir)
            self.assertEqual(len(spy.call_args_list), 4)
            for call in spy.call_args_list:
                ylabel = call.args[2]
                self.assertIn("TSK (ocean)", ylabel)
                self.assertTrue(str(call.args[3]).endswith((".png", ".pdf")))
            self.assertEqual(
                sorted(p.name for p in tmp_dir.iterdir()),
                ["tsk_rmse_absolute.pdf", "tsk_rmse_absolute.png",
                 "tsk_rmse_relative.pdf", "tsk_rmse_relative.png"])
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)

    def test_nr_ocean_mask_epsilon(self):
        nr = np.array([1.0, 1.0, 1.0, 1.0, np.nan, 1.0])
        land = np.array([0.0, 1e-12, 1e-6, np.nan, 0.0, -1e-12])
        np.testing.assert_array_equal(
            mwr_ocean.nr_ocean_mask(nr, land),
            [True, True, False, False, False, True])

    def test_resume_hits_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            mtimes = {p.name: p.stat().st_mtime_ns
                      for p in (out_copy / "cache").glob("*.npz")}
            audit_before = (out_copy / "mask_audit.csv").read_bytes()
            tsk_before = (out_copy / "tsk_rmse_timeseries.csv").read_bytes()
            with mock.patch.object(
                    plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
                with redirect_stdout(io.StringIO()) as out:
                    mwr_ocean.main([
                        "--root", str(self.root_dir),
                        "--csv-dir", str(self.csv_dir),
                        "--old-cache-dir", str(self.old_cache_dir),
                        "--out-dir", str(out_copy), "--workers", "1",
                    ])
            self.assertEqual(rf.call_count, 0)
            text = out.getvalue()
            self.assertEqual(text.count(": hit"), len(INTEGRATION_TIMES))
            self.assertEqual(
                mtimes, {p.name: p.stat().st_mtime_ns
                         for p in (out_copy / "cache").glob("*.npz")})
            self.assertEqual((out_copy / "mask_audit.csv").read_bytes(), audit_before)
            self.assertEqual(
                (out_copy / "tsk_rmse_timeseries.csv").read_bytes(), tsk_before)

            # Corrupt one cached NPZ version -> only that time recomputes, no T2.
            path = out_copy / "cache" / "0600.npz"
            arrays = self._load_cache(out_copy / "cache", MEMBER_LAND_TIME)
            meta = json.loads(mwr_cache._scalar_str(arrays["metadata"]))
            meta["cache_version"] = "stale"
            arrays["metadata"] = np.array(json.dumps(meta))
            mwr_cache.save_cache_atomic(path, arrays)
            with mock.patch.object(
                    plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
                with redirect_stdout(io.StringIO()) as out:
                    mwr_ocean.main([
                        "--root", str(self.root_dir),
                        "--csv-dir", str(self.csv_dir),
                        "--old-cache-dir", str(self.old_cache_dir),
                        "--out-dir", str(out_copy), "--workers", "1",
                    ])
            self.assertIn("Done 2018-09-10_06:00:00 (2/4): computed", out.getvalue())
            self.assertEqual(out.getvalue().count(": hit"), len(INTEGRATION_TIMES) - 1)
            for _, variables in [(Path(c.args[0]), tuple(c.args[1]))
                                 for c in rf.call_args_list]:
                self.assertNotIn("T2", variables)
            self.assertTrue(any("TSK" in tuple(c.args[1]) for c in rf.call_args_list))

    def test_parallel_workers_partial_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            (out_copy / "cache" / "0830.npz").unlink()
            audit_before = (out_copy / "mask_audit.csv").read_bytes()
            with redirect_stdout(io.StringIO()) as out:
                mwr_ocean.main([
                    "--root", str(self.root_dir),
                    "--csv-dir", str(self.csv_dir),
                    "--old-cache-dir", str(self.old_cache_dir),
                    "--out-dir", str(out_copy), "--workers", "2",
                ])
            text = out.getvalue()
            self.assertEqual(text.count(": computed"), 1)
            self.assertEqual(text.count(": hit"), len(INTEGRATION_TIMES) - 1)
            self.assertIn("Done 2018-09-10_08:30:00 (3/4): computed", text)
            self.assertTrue((out_copy / "cache" / "0830.npz").is_file())
            self.assertEqual((out_copy / "mask_audit.csv").read_bytes(), audit_before)

    def test_unmasked_old_rmse_mismatch_is_rejected_before_accepting(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            (out_copy / "cache" / "0600.npz").unlink()
            orig_read = plot_rmse.read_fields

            def perturbed(path, variables):
                lats, lons, fields = orig_read(path, variables)
                if tuple(variables) == ("TSK",) and "oceanAssim0Run0" in str(path):
                    fields = dict(fields)
                    fields["TSK"] = fields["TSK"] + 1.0
                return lats, lons, fields

            with mock.patch.object(plot_rmse, "read_fields", side_effect=perturbed):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, "RMSE mismatch for TSK"):
                        mwr_ocean.main([
                            "--root", str(self.root_dir),
                            "--csv-dir", str(self.csv_dir),
                            "--old-cache-dir", str(self.old_cache_dir),
                            "--out-dir", str(out_copy), "--workers", "1",
                        ])
            self.assertFalse((out_copy / "cache" / "0600.npz").exists())


if __name__ == "__main__":
    unittest.main()
