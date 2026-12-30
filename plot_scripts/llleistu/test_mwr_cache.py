#!/usr/bin/env python3
"""Synthetic tests for mwr_cache (metrics, radial, maps, resume, exclusions)."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.interpolate import LinearNDInterpolator

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import plot_rmse

CLAT, CLON = 20.0, 120.0
NR_LAT, NR_LON = np.meshgrid(
    np.arange(18.0, 22.001, 0.25), np.arange(118.0, 122.001, 0.25), indexing="ij")
MLAT, MLON = np.meshgrid(
    np.arange(18.125, 22.0, 0.25), np.arange(118.125, 122.0, 0.25), indexing="ij")
FULL_TIMES = mwr_cache.expected_times()
INTEGRATION_TIMES = (
    datetime(2018, 9, 10, 3, 0),
    datetime(2018, 9, 10, 6, 0),
    datetime(2018, 9, 10, 8, 30),
    datetime(2018, 9, 10, 9, 0),
)
INTEGRATION_MEMBERS = ["033", "034", "048", "049"]


def brute_crps(ensemble: np.ndarray, obs: np.ndarray) -> np.ndarray:
    ens = np.asarray(ensemble, dtype=float)
    n = ens.shape[0]
    term1 = np.mean(np.abs(ens - obs), axis=0)
    pair = np.abs(ens[:, None, :] - ens[None, :, :]).sum(axis=(0, 1))
    return term1 - 0.5 * pair / (n * n)


def write_nc(path: Path, lat: np.ndarray, lon: np.ndarray,
             t2: np.ndarray, tsk: np.ndarray,
             psfc: np.ndarray | None = None, include_t2: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("south_north", lat.shape[0])
        nc.createDimension("west_east", lat.shape[1])
        for name, arr in (("XLAT", lat), ("XLONG", lon)):
            nc.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = arr
        if include_t2:
            nc.createVariable("T2", "f4", ("Time", "south_north", "west_east"))[0] = t2
        nc.createVariable("TSK", "f4", ("Time", "south_north", "west_east"))[0] = tsk
        if psfc is not None:
            nc.createVariable(
                "PSFC", "f4", ("Time", "south_north", "west_east"))[0] = psfc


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


def metadata_rows(times, variable: str = "T2"):
    rows = []
    for t in times:
        tname = plot_rmse.wrf_time_name(t)
        excluded = list(mwr_cache.EXCLUSIONS[variable].get(t, ()))
        n_members = len(plot_rmse.MEMBERS) - len(excluded)
        cycle = plot_rmse.cycle_dir_for_time(t)
        for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
            rows.append({
                "time": tname,
                "experiment": exp,
                "filter": filt,
                "center_lat": CLAT,
                "center_lon": CLON,
                "center_pressure": 95000.0,
                "n_members": n_members,
                "excluded_members": ";".join(excluded),
                "source_cycle": cycle,
                "rmse_k": 1.0 + 0.1 * gi,
            })
    return rows


def write_metadata_csvs(csv_dir: Path, rows_t2, rows_tsk) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    fields = list(mwr_cache.REQUIRED_CSV_COLS) + ["rmse_k"]
    for var, rows in (("t2", rows_t2), ("tsk", rows_tsk)):
        with open(csv_dir / f"{var}_rmse_timeseries.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


class MetricsTest(unittest.TestCase):
    def test_crps_against_brute_force(self):
        rng = np.random.default_rng(20261230)
        for n in (1, 2, 3, 8, 50):
            ens = rng.normal(size=(n, 5))
            obs = rng.normal(size=(5,))
            np.testing.assert_allclose(
                mwr_cache.empirical_crps_pointwise(ens, obs),
                brute_crps(ens, obs), rtol=1e-12, atol=1e-12, err_msg=f"n={n}")
            ens1 = rng.normal(size=(n,))
            obs0 = 0.37
            got1 = mwr_cache.empirical_crps_pointwise(ens1, obs0)
            brute1 = (np.mean(np.abs(ens1 - obs0))
                      - 0.5 * np.sum(np.abs(ens1[:, None] - ens1[None, :])) / (n * n))
            self.assertAlmostEqual(float(got1), float(brute1), places=12)
        self.assertAlmostEqual(
            float(mwr_cache.empirical_crps_pointwise(np.array([0.0, 2.0]), 1.0)), 0.5)
        self.assertAlmostEqual(
            float(mwr_cache.empirical_crps_pointwise(np.array([1.0]), 3.0)), 2.0)
        self.assertAlmostEqual(
            float(mwr_cache.empirical_crps_pointwise(np.array([1.0, 1.0]), 0.0)), 1.0)

    def test_ensemble_metrics_and_relative_km_and_rings(self):
        ens = np.array([[0.0, 0.0], [2.0, 0.0]])
        obs = np.array([1.0, 0.0])
        got = mwr_cache.ensemble_metrics(ens, obs)
        np.testing.assert_allclose(got, [0.0, 1.0, 0.25], rtol=0, atol=1e-12)
        single = mwr_cache.ensemble_metrics(np.array([[2.0]]), np.array([0.0]))
        self.assertAlmostEqual(single[0], 2.0)
        self.assertTrue(np.isnan(single[1]))
        self.assertAlmostEqual(single[2], 2.0)

        x, y = mwr_cache.relative_km(
            np.array([CLAT, CLAT + 1.0]), np.array([CLON + 1.0, CLON]), CLAT, CLON)
        km_per_deg = mwr_cache.EARTH_RADIUS_KM * math.pi / 180.0
        self.assertAlmostEqual(float(x[0]), km_per_deg * math.cos(math.radians(CLAT)), places=9)
        self.assertAlmostEqual(float(y[1]), km_per_deg, places=9)
        self.assertAlmostEqual(float(x[1]), 0.0, places=9)
        self.assertAlmostEqual(float(y[0]), 0.0, places=9)
        np.testing.assert_array_equal(
            mwr_cache.ring_indices(np.array([0.0, 9.99, 10.0, 149.99, 150.0])),
            [0, 0, 1, 14, 14])


class CsvValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv_dir = Path(tmp.name) / "csv"

    def test_metadata_validation_prior_and_stale_tsk(self):
        rows_t2 = metadata_rows(FULL_TIMES, "T2")
        rows_tsk = metadata_rows(FULL_TIMES, "TSK")
        write_metadata_csvs(self.csv_dir, rows_t2, rows_tsk)
        summaries, _ = mwr_cache.load_csv_summary(self.csv_dir)
        self.assertEqual(len(summaries), 18)
        self.assertEqual(summaries[datetime(2018, 9, 10, 3, 0)]["source_cycle"], "10_00_00")
        self.assertEqual(summaries[datetime(2018, 9, 10, 6, 0)]["source_cycle"], "10_03_00")
        self.assertEqual(summaries[datetime(2018, 9, 10, 9, 0)]["source_cycle"], "10_06_00")
        t0830 = datetime(2018, 9, 10, 8, 30)
        self.assertEqual(summaries[t0830]["excluded_members"],
                         {"T2": ["033", "048"], "TSK": ["033"]})
        self.assertEqual(summaries[t0830]["n_members"], {"T2": 48, "TSK": 49})
        self.assertEqual(summaries[datetime(2018, 9, 10, 8, 0)]["n_members"],
                         {"T2": 50, "TSK": 50})
        self.assertEqual(summaries[t0830]["center"], [CLAT, CLON, 95000.0])

        stale_tsk = [dict(r) for r in rows_tsk]
        for r in stale_tsk:
            if r["time"] == "2018-09-10_08:30:00":
                r["excluded_members"] = "33"
        write_metadata_csvs(self.csv_dir, rows_t2, stale_tsk)
        with self.assertRaisesRegex(ValueError, "excluded_members"):
            mwr_cache.load_csv_summary(self.csv_dir)

        stale_tsk = [dict(r) for r in rows_tsk]
        for r in stale_tsk:
            if r["time"] == "2018-09-10_08:30:00":
                r["n_members"] = 48
        write_metadata_csvs(self.csv_dir, rows_t2, stale_tsk)
        with self.assertRaisesRegex(ValueError, "n_members"):
            mwr_cache.load_csv_summary(self.csv_dir)

        stale_t2 = [dict(r) for r in rows_t2]
        for r in stale_t2:
            if r["time"] == "2018-09-10_08:30:00":
                r["excluded_members"] = "033"
                r["n_members"] = 49
        write_metadata_csvs(self.csv_dir, stale_t2, rows_tsk)
        with self.assertRaisesRegex(ValueError, "excluded_members"):
            mwr_cache.load_csv_summary(self.csv_dir)

        bad_cycle = [dict(r) for r in rows_t2]
        bad_cycle[0]["source_cycle"] = "10_03_00"
        write_metadata_csvs(self.csv_dir, bad_cycle, rows_tsk)
        with self.assertRaisesRegex(ValueError, "source_cycle"):
            mwr_cache.load_csv_summary(self.csv_dir)

        bad_center = [dict(r) for r in rows_t2]
        bad_center[1]["center_lat"] = CLAT + 0.1
        write_metadata_csvs(self.csv_dir, bad_center, rows_tsk)
        with self.assertRaisesRegex(ValueError, "center"):
            mwr_cache.load_csv_summary(self.csv_dir)

        write_metadata_csvs(self.csv_dir, rows_t2[:-1], rows_tsk)
        with self.assertRaisesRegex(ValueError, "expected .* rows"):
            mwr_cache.load_csv_summary(self.csv_dir)


class SyntheticIntegrationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "root"
        self.csv_dir = self.tmp / "csv"
        self.cache_dir = self.tmp / "cache"
        self.csv_dir.mkdir(parents=True)
        self.members_patch = patch.object(plot_rmse, "MEMBERS", INTEGRATION_MEMBERS)
        self.members_patch.start()
        self.addCleanup(self.members_patch.stop)
        self.times_patch = patch.object(
            mwr_cache, "expected_times", return_value=INTEGRATION_TIMES)
        self.times_patch.start()
        self.addCleanup(self.times_patch.stop)
        self._write_synthetic_inputs()

    def _write_synthetic_inputs(self):
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        for t in INTEGRATION_TIMES:
            excluded_by_var = {
                var: set(mwr_cache.EXCLUSIONS[var].get(t, ()))
                for var in mwr_cache.VARIABLES
            }
            write_nc(plot_rmse.nr_file(self.root, t), NR_LAT, NR_LON,
                     nr_field("T2"), nr_field("TSK"), psfc=psfc)
            for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
                for mi, member in enumerate(INTEGRATION_MEMBERS):
                    active = [var for var in mwr_cache.VARIABLES
                              if member not in excluded_by_var[var]]
                    if not active:
                        continue
                    e_t2 = error_field("T2", gi, mi, MLAT, MLON)
                    e_tsk = error_field("TSK", gi, mi, MLAT, MLON)
                    write_nc(
                        plot_rmse.member_file(self.root, exp, filt, member, t),
                        MLAT, MLON,
                        nr_field("T2", MLAT, MLON) + e_t2,
                        nr_field("TSK", MLAT, MLON) + e_tsk,
                        include_t2="T2" in active,
                    )
        records = {var: [] for var in mwr_cache.VARIABLES}
        for var in mwr_cache.VARIABLES:
            for t in INTEGRATION_TIMES:
                excluded = mwr_cache.EXCLUSIONS[var].get(t, ())
                res = plot_rmse.evaluate_time_variables(
                    self.root, t, (var,), excluded)
                records[var].extend(res[var])
        for var in mwr_cache.VARIABLES:
            pd.DataFrame.from_records(records[var]).to_csv(
                self.csv_dir / f"{var.lower()}_rmse_timeseries.csv", index=False)

    def _load_cache(self, t: datetime) -> dict:
        path = self.cache_dir / f"{t.strftime('%H%M')}.npz"
        arrays = {}
        with np.load(path, allow_pickle=False) as z:
            for key in mwr_cache.CACHE_KEYS:
                arrays[key] = z[key]
        arrays["metadata"] = json.loads(str(arrays["metadata"].item()))
        return arrays

    def _run_main(self, workers: int = 1) -> str:
        out = io.StringIO()
        with redirect_stdout(out):
            mwr_cache.main([
                "--root", str(self.root), "--csv-dir", str(self.csv_dir),
                "--cache-dir", str(self.cache_dir), "--workers", str(workers),
            ])
        return out.getvalue()

    def test_map_mse_is_per_group_against_synthetic_truth(self):
        self._run_main(workers=1)
        t0 = INTEGRATION_TIMES[0]
        cache = self._load_cache(t0)
        dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
        radius = dist <= plot_rmse.INNER_RADIUS_KM
        x_km, y_km = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)
        for vi, var in enumerate(mwr_cache.VARIABLES):
            interp = plot_rmse._nr_interpolator(
                NR_LAT, NR_LON, nr_field(var), CLAT, CLON, var,
                plot_rmse.nr_file(self.root, t0))
            obs_native = np.asarray(interp(MLON, MLAT), dtype=float)
            mask = radius & np.isfinite(obs_native)
            for gi in range(len(mwr_cache.GROUPS)):
                errs = np.stack([
                    error_field(var, gi, mi, MLAT, MLON)[mask]
                    for mi in range(len(INTEGRATION_MEMBERS))
                ])
                avg_sq = np.mean(errs ** 2, axis=0)
                lin = LinearNDInterpolator(
                    np.column_stack((x_km[mask], y_km[mask])), avg_sq,
                    fill_value=np.nan)
                expected = np.asarray(
                    lin(mwr_cache._MAP_X, mwr_cache._MAP_Y), dtype=float)
                expected[~mwr_cache._MAP_IN_DISK] = np.nan
                np.testing.assert_allclose(
                    cache["maps"][vi, gi], expected, rtol=0, atol=5e-4,
                    equal_nan=True,
                    err_msg=f"map MSE mismatch for {var} group {gi}")

    def test_metrics_radial_maps_prior_exclusion_resume_and_workers(self):
        out = self._run_main(workers=1)
        self.assertIn("Done 2018-09-10_03:00:00 (1/4): computed", out)
        names = sorted(p.name for p in self.cache_dir.glob("*.npz"))
        self.assertEqual(names, ["0300.npz", "0600.npz", "0830.npz", "0900.npz"])

        # Structure, metadata, prior cycles and exclusions.
        cycles = {
            datetime(2018, 9, 10, 3, 0): "10_00_00",
            datetime(2018, 9, 10, 6, 0): "10_03_00",
            datetime(2018, 9, 10, 8, 30): "10_06_00",
            datetime(2018, 9, 10, 9, 0): "10_06_00",
        }
        for t in INTEGRATION_TIMES:
            c = self._load_cache(t)
            self.assertEqual(c["time"].shape, ())
            self.assertEqual(str(c["time"].item()), plot_rmse.wrf_time_name(t))
            self.assertEqual(c["metrics"].shape, (2, 6, 3))
            self.assertEqual(c["radial"].shape, (2, 6, 15))
            self.assertEqual(c["maps"].shape, (2, 6, 101, 101))
            self.assertEqual(c["member_rmse"].shape, (2, 6))
            meta = c["metadata"]
            self.assertEqual(meta["cache_version"], mwr_cache.CACHE_VERSION)
            self.assertEqual(meta["source_cycle"], cycles[t])
            self.assertEqual(meta["center"], [CLAT, CLON, 101000.0])
            if t.hour == 8 and t.minute == 30:
                expected_excluded = {"T2": ["033", "048"], "TSK": ["033"]}
            else:
                expected_excluded = {"T2": [], "TSK": []}
            self.assertEqual(meta["excluded_members"], expected_excluded)
            expected_n = {
                var: len(INTEGRATION_MEMBERS) - len(expected_excluded[var])
                for var in mwr_cache.VARIABLES
            }
            self.assertEqual(meta["n_members"], expected_n)
            selected = [
                m for m in INTEGRATION_MEMBERS
                if any(m not in expected_excluded[var]
                       for var in mwr_cache.VARIABLES)
            ]
            self.assertEqual(len(meta["inputs"]), 1 + 6 * len(selected))
            input_paths = [path for path, _, _ in meta["inputs"]]
            for member in INTEGRATION_MEMBERS:
                token = f"/{member}/"
                if member in selected:
                    self.assertEqual(
                        sum(token in path for path in input_paths), 6,
                        f"member {member} should be read once per group at {t}")
                else:
                    self.assertFalse(any(token in path for path in input_paths))
            if expected_excluded["T2"]:
                self.assertTrue(any("/048/" in path for path in input_paths))
                self.assertFalse(any("/033/" in path for path in input_paths))

        # CSV cross-check for all times/groups/variables.
        summaries, _ = mwr_cache.load_csv_summary(
            self.csv_dir, times=INTEGRATION_TIMES, members=INTEGRATION_MEMBERS)
        for t in INTEGRATION_TIMES:
            mr = self._load_cache(t)["member_rmse"]
            for vi, var in enumerate(mwr_cache.VARIABLES):
                for gi in range(6):
                    ref = summaries[t]["csv_rmse"][var][gi]
                    self.assertLessEqual(abs(mr[vi, gi] - ref), 1e-6)

        # Metrics and radial against independent synthetic calculation (T2, group 0, 03:00).
        t0 = INTEGRATION_TIMES[0]
        c0 = self._load_cache(t0)
        dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
        radius = dist <= plot_rmse.INNER_RADIUS_KM
        errs = np.stack([
            error_field("T2", 0, mi, MLAT, MLON) for mi in range(len(INTEGRATION_MEMBERS))
        ])[:, radius]
        obs = np.zeros(errs.shape[1])
        exp_rmse = float(np.sqrt(np.mean(np.mean(errs, axis=0) ** 2)))
        exp_spread = float(np.sqrt(np.mean(np.var(errs, axis=0, ddof=1))))
        exp_crps = float(np.mean(brute_crps(errs, obs)))
        np.testing.assert_allclose(
            c0["metrics"][0, 0], [exp_rmse, exp_spread, exp_crps],
            rtol=0, atol=5e-4)

        rings = np.clip(np.floor(dist / 10.0).astype(int), 0, 14)
        exp_radial = np.full(15, np.nan)
        member_ring = []
        for mi in range(len(INTEGRATION_MEMBERS)):
            e = error_field("T2", 0, mi, MLAT, MLON)
            vals = []
            for k in range(15):
                rmask = radius & (rings == k)
                vals.append(float(np.sqrt(np.mean(e[rmask] ** 2))) if rmask.any() else np.nan)
            member_ring.append(vals)
        member_ring = np.asarray(member_ring)
        for k in range(15):
            finite = np.isfinite(member_ring[:, k])
            if finite.any():
                exp_radial[k] = float(np.mean(member_ring[finite, k]))
        np.testing.assert_allclose(
            c0["radial"][0, 0], exp_radial, rtol=0, atol=5e-4, equal_nan=True)

        # Map grid orientation (axis 0 y north, axis 1 x east) and disk mask.
        axis = mwr_cache.MAP_AXIS_KM
        self.assertEqual(axis.shape, (101,))
        self.assertAlmostEqual(float(axis[1] - axis[0]), 3.0)
        zero = int(np.where(np.isclose(axis, 0.0))[0][0])
        pos = int(np.where(np.isclose(axis, 48.0))[0][0])
        neg = int(np.where(np.isclose(axis, -48.0))[0][0])
        m = c0["maps"][0, 0]
        self.assertGreater(m[pos, zero], m[neg, zero])
        self.assertGreater(m[zero, pos], m[zero, neg])
        self.assertTrue(np.isnan(m[0, 0]))
        self.assertTrue(np.isnan(m[-1, -1]))
        finite_map = np.isfinite(m)
        self.assertTrue(finite_map.any())
        self.assertTrue(np.all(m[finite_map] >= 0.0))
        self.assertTrue(np.all(np.isnan(m[~mwr_cache._MAP_IN_DISK])))

        # Resume: hits do not read raw files or rewrite cache.
        mtimes = {p.name: p.stat().st_mtime_ns for p in self.cache_dir.glob("*.npz")}
        with patch.object(plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
            out = self._run_main(workers=1)
        self.assertEqual(rf.call_count, 0)
        self.assertIn(": hit", out)
        self.assertEqual(
            mtimes, {p.name: p.stat().st_mtime_ns for p in self.cache_dir.glob("*.npz")})

        # Input mtime change invalidates only that time; 08:30 reads NR + 18 files
        # (3 selected members per group: 033 excluded, 048 selected for TSK).
        member_path = plot_rmse.member_file(
            self.root, *mwr_cache.GROUPS[0], "034", t0.replace(hour=8, minute=30))
        st = member_path.stat()
        os.utime(member_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        with patch.object(plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
            out = self._run_main(workers=1)
        self.assertEqual(rf.call_count, 19)
        opened = [call.args[0] for call in rf.call_args_list]
        self.assertEqual(len(opened), len(set(opened)))
        file_048 = plot_rmse.member_file(
            self.root, *mwr_cache.GROUPS[0], "048", t0.replace(hour=8, minute=30))
        self.assertIn(file_048, opened)
        vars_048 = [call.args[1] for call in rf.call_args_list
                    if call.args[0] == file_048]
        self.assertEqual(vars_048, [["TSK"]])
        self.assertFalse(any("/033/" in str(p) for p in opened))
        self.assertIn("Done 2018-09-10_08:30:00 (3/4): computed", out)
        self.assertIn("Done 2018-09-10_03:00:00 (1/4): hit", out)
        c0830 = self._load_cache(datetime(2018, 9, 10, 8, 30))
        changed = [e for e in c0830["metadata"]["inputs"] if e[0] == str(member_path.resolve())]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0][2], member_path.stat().st_mtime_ns)

        # Cache version mismatch invalidates only that time (03:00 reads 1 + 6*4 = 25).
        cache_0300 = self.cache_dir / "0300.npz"
        arrays = {}
        with np.load(cache_0300, allow_pickle=False) as z:
            for key in z.files:
                arrays[key] = z[key]
        meta = json.loads(str(arrays["metadata"].item()))
        meta["cache_version"] = "old_version"
        arrays["metadata"] = np.array(json.dumps(meta))
        mwr_cache.save_cache_atomic(cache_0300, arrays)
        with patch.object(plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
            out = self._run_main(workers=1)
        self.assertEqual(rf.call_count, 25)
        self.assertIn("Done 2018-09-10_03:00:00 (1/4): computed", out)
        self.assertEqual(
            self._load_cache(datetime(2018, 9, 10, 3, 0))["metadata"]["cache_version"],
            mwr_cache.CACHE_VERSION)

        # CSV mtime change invalidates all times; run in parallel workers.
        csv_path = self.csv_dir / "tsk_rmse_timeseries.csv"
        st = csv_path.stat()
        os.utime(csv_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        before = {p.name: p.stat().st_mtime_ns for p in self.cache_dir.glob("*.npz")}
        out = self._run_main(workers=2)
        self.assertEqual(out.count(": computed"), 4)
        after = {p.name: p.stat().st_mtime_ns for p in self.cache_dir.glob("*.npz")}
        for name in before:
            self.assertGreater(after[name], before[name])
        new_sig = self._load_cache(datetime(2018, 9, 10, 3, 0))["metadata"]["csv_inputs"]
        tsk_sig = [e for e in new_sig if e[0].endswith("tsk_rmse_timeseries.csv")]
        self.assertEqual(len(tsk_sig), 1)
        self.assertEqual(tsk_sig[0][2], csv_path.stat().st_mtime_ns)

    def test_rejects_nonfinite_inside_valid_disk(self):
        t = INTEGRATION_TIMES[0]
        member = plot_rmse.member_file(
            self.root, *mwr_cache.GROUPS[0], "034", t)
        t2 = nr_field("T2", MLAT, MLON) + error_field("T2", 0, 1, MLAT, MLON)
        tsk = nr_field("TSK", MLAT, MLON) + error_field("TSK", 0, 1, MLAT, MLON)
        dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
        inside = np.argwhere(dist <= plot_rmse.INNER_RADIUS_KM)[0]
        bad = t2.copy()
        bad[tuple(inside)] = np.nan
        write_nc(member, MLAT, MLON, bad, tsk)
        with self.assertRaisesRegex(ValueError, "non-finite T2"):
            self._run_main(workers=1)

        outside = np.argwhere(dist > plot_rmse.INNER_RADIUS_KM)[0]
        bad_outside = t2.copy()
        bad_outside[tuple(outside)] = np.nan
        write_nc(member, MLAT, MLON, bad_outside, tsk)
        out = self._run_main(workers=1)
        self.assertIn("Done 2018-09-10_03:00:00 (1/4): computed", out)

    def test_stale_cache_metadata_shape_is_rejected(self):
        self._run_main(workers=1)
        cache_path = self.cache_dir / "0830.npz"
        arrays = {}
        with np.load(cache_path, allow_pickle=False) as z:
            for key in z.files:
                arrays[key] = z[key]
        meta = json.loads(str(arrays["metadata"].item()))
        meta["excluded_members"] = ["033", "048"]
        meta["n_members"] = 2
        arrays["metadata"] = np.array(json.dumps(meta))
        mwr_cache.save_cache_atomic(cache_path, arrays)
        out = self._run_main(workers=1)
        self.assertIn("Done 2018-09-10_08:30:00 (3/4): computed", out)
        self.assertEqual(
            self._load_cache(datetime(2018, 9, 10, 8, 30))["metadata"]["excluded_members"],
            {"T2": ["033", "048"], "TSK": ["033"]})


if __name__ == "__main__":
    unittest.main()
