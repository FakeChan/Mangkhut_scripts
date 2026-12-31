#!/usr/bin/env python3
"""Synthetic tests for mwr_ensmean (ensemble-mean-field MWR extraction)."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_ensmean
import mwr_ocean
import plot_rmse

CLAT, CLON = 20.0, 120.0
NR_LAT, NR_LON = np.meshgrid(
    np.arange(18.0, 22.001, 0.25), np.arange(118.0, 122.001, 0.25), indexing="ij")
_MEMBER_OFF = np.arange(-24, 25) * 0.0625
MLAT, MLON = np.meshgrid(CLAT + _MEMBER_OFF, CLON + _MEMBER_OFF, indexing="ij")
INTEGRATION_TIMES = (
    datetime(2018, 9, 10, 3, 0),
    datetime(2018, 9, 10, 6, 0),
    datetime(2018, 9, 10, 8, 30),
    datetime(2018, 9, 10, 9, 0),
)
INTEGRATION_MEMBERS = ["033", "034", "048", "049"]
MEMBER_LAND_IDX = (24, 28)  # 06:00, only oceanAssim0Run0/EAKF member 034
NR_LAND_IDX = (8, 10)       # 08:30, NR vertex at lat=20.0, lon=120.5
NR_LAND_TIME = datetime(2018, 9, 10, 8, 30)
MEMBER_LAND_TIME = datetime(2018, 9, 10, 6, 0)


def nr_field(var: str, lat: np.ndarray = NR_LAT, lon: np.ndarray = NR_LON) -> np.ndarray:
    if var == "T2":
        return 300.0 + 1.5 * (lat - CLAT) + 2.5 * (lon - CLON)
    return 295.0 - 0.8 * (lat - CLAT) + 1.2 * (lon - CLON)


def error_field(var: str, gi: int, mi: int, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    x, y = mwr_cache.relative_km(lat, lon, CLAT, CLON)
    if var == "T2":
        return 0.8 + 0.25 * gi + 0.15 * mi + 0.04 * mi * mi + 0.01 * y + 0.02 * x
    return 0.4 + 0.12 * gi + 0.07 * mi + 0.03 * mi * mi - 0.015 * y + 0.008 * x


def cancellation_error(var: str, gi: int, mi: int, lat: np.ndarray,
                       lon: np.ndarray) -> np.ndarray:
    sign = {1: 1.0, 3: -1.0}.get(mi, 0.0)
    x, y = mwr_cache.relative_km(lat, lon, CLAT, CLON)
    amp = (1.5 if var == "T2" else 1.0) + 0.1 * gi
    return sign * (amp + 0.01 * x - 0.005 * y)


def write_nc(path: Path, lat: np.ndarray, lon: np.ndarray,
             t2: np.ndarray | None, tsk: np.ndarray, landmask: np.ndarray,
             psfc: np.ndarray | None = None) -> None:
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
        nc.createVariable(
            "LANDMASK", "f4", ("Time", "south_north", "west_east"))[0] = landmask
        if psfc is not None:
            nc.createVariable(
                "PSFC", "f4", ("Time", "south_north", "west_east"))[0] = psfc


def build_fixture(base: Path, error_fn, times) -> dict:
    root = base / "root"
    csv_dir = base / "csv"
    old_cache_dir = base / "old_cache"
    ocean_dir = base / "ocean"
    out_dir = base / "out"
    csv_dir.mkdir(parents=True)
    for t in times:
        excluded_by_var = {
            var: set(mwr_cache.EXCLUSIONS[var].get(t, ()))
            for var in mwr_cache.VARIABLES
        }
        nr_land = np.zeros_like(NR_LAT)
        if t == NR_LAND_TIME:
            nr_land[NR_LAND_IDX] = 1.0
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        write_nc(plot_rmse.nr_file(root, t), NR_LAT, NR_LON,
                 nr_field("T2"), nr_field("TSK"), nr_land, psfc=psfc)
        for gi, (exp, filt) in enumerate(mwr_cache.GROUPS):
            for mi, member in enumerate(INTEGRATION_MEMBERS):
                active = [var for var in mwr_cache.VARIABLES
                          if member not in excluded_by_var[var]]
                if not active:
                    continue
                land = np.zeros_like(MLAT)
                if t == MEMBER_LAND_TIME and gi == 0 and member == "034":
                    land[MEMBER_LAND_IDX] = 1.0
                e_t2 = error_fn("T2", gi, mi, MLAT, MLON)
                e_tsk = error_fn("TSK", gi, mi, MLAT, MLON)
                write_nc(
                    plot_rmse.member_file(root, exp, filt, member, t),
                    MLAT, MLON,
                    nr_field("T2", MLAT, MLON) + e_t2 if "T2" in active else None,
                    nr_field("TSK", MLAT, MLON) + e_tsk,
                    land)
    records = {var: [] for var in mwr_cache.VARIABLES}
    for var in mwr_cache.VARIABLES:
        for t in times:
            excluded = mwr_cache.EXCLUSIONS[var].get(t, ())
            res = plot_rmse.evaluate_time_variables(root, t, (var,), excluded)
            records[var].extend(res[var])
    for var in mwr_cache.VARIABLES:
        pd.DataFrame.from_records(records[var]).to_csv(
            csv_dir / f"{var.lower()}_rmse_timeseries.csv", index=False)
    with redirect_stdout(io.StringIO()):
        mwr_cache.main(["--root", str(root), "--csv-dir", str(csv_dir),
                        "--cache-dir", str(old_cache_dir), "--workers", "1"])
        with mock.patch.object(mwr_ocean, "_write_tsk_plots", return_value=[]), \
                mock.patch.object(mwr_ocean, "write_mwr_figures", return_value=[]):
            mwr_ocean.main([
                "--root", str(root), "--csv-dir", str(csv_dir),
                "--old-cache-dir", str(old_cache_dir),
                "--out-dir", str(ocean_dir), "--workers", "1"])
    return {"root": root, "csv_dir": csv_dir, "old_cache_dir": old_cache_dir,
            "ocean_dir": ocean_dir, "out_dir": out_dir}


def load_cache(cache_dir: Path, t: datetime) -> dict:
    path = Path(cache_dir) / f"{t.strftime('%H%M')}.npz"
    with np.load(path, allow_pickle=False) as z:
        return {key: np.asarray(z[key]) for key in z.files}


def cache_meta(arrays: dict) -> dict:
    return json.loads(mwr_cache._scalar_str(arrays["metadata"]))


def expected_masks(root: Path, ocean_dir: Path, t: datetime) -> dict:
    nrf = plot_rmse.nr_file(root, t)
    nr_lats, nr_lons, fields = plot_rmse.read_fields(nrf, ["T2", "TSK", "LANDMASK"])
    interp_t2 = plot_rmse._nr_interpolator(
        nr_lats, nr_lons, fields["T2"], CLAT, CLON, "T2", nrf)
    t2_on = np.asarray(interp_t2(MLON, MLAT), dtype=float)
    interp_tsk = mwr_ocean._nr_tsk_land_interpolator(
        nr_lats, nr_lons, fields["TSK"], fields["LANDMASK"], CLAT, CLON, nrf)
    res = np.asarray(interp_tsk(MLON, MLAT), dtype=float)
    tsk_on = res[..., 0]
    nr_ocean = mwr_ocean.nr_ocean_mask(tsk_on, res[..., 1])
    dist = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
    radius = dist <= plot_rmse.INNER_RADIUS_KM
    x, y = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)
    t2_base = radius & np.isfinite(t2_on)
    tsk_orig = radius & np.isfinite(tsk_on)
    old_meta = cache_meta(load_cache(ocean_dir / "cache", t))
    if old_meta["support"]["removed"] > 0:
        tsk_support = tsk_orig & nr_ocean
        excluded_tsk = set(mwr_cache.EXCLUSIONS["TSK"].get(t, ()))
        active = [m for m in INTEGRATION_MEMBERS if m not in excluded_tsk]
        for exp, filt in mwr_cache.GROUPS:
            for member in active:
                path = plot_rmse.member_file(root, exp, filt, member, t)
                with Dataset(path) as nc:
                    lm = np.ma.asarray(nc.variables["LANDMASK"][0], dtype=float)
                lm = np.asarray(np.ma.filled(lm, np.nan), dtype=float)
                tsk_support &= np.isfinite(lm) & (lm == 0.0)
    else:
        tsk_support = tsk_orig
    return {
        "t2_on": t2_on, "tsk_on": tsk_on, "t2_base": t2_base,
        "tsk_orig": tsk_orig, "tsk_support": tsk_support,
        "ring": mwr_cache.ring_indices(dist), "x": x, "y": y,
        "nr_ocean": nr_ocean,
    }


def expected_arrays(root: Path, ocean_dir: Path, t: datetime, error_fn,
                    member_override: dict | None = None) -> dict:
    masks = expected_masks(root, ocean_dir, t)
    n_groups = len(mwr_cache.GROUPS)
    out = {
        "ensmean_rmse": np.full((2, n_groups), np.nan),
        "radial": np.full((2, n_groups, mwr_cache.N_RINGS), np.nan),
        "maps": np.full((2, n_groups) + mwr_cache._MAP_X.shape, np.nan),
    }
    for vi, var in enumerate(mwr_cache.VARIABLES):
        obs = masks["t2_on"] if var == "T2" else masks["tsk_on"]
        support = masks["t2_base"] if var == "T2" else masks["tsk_support"]
        for gi in range(n_groups):
            if member_override and (var, gi) in member_override:
                active = member_override[(var, gi)]
            else:
                excluded = set(mwr_cache.EXCLUSIONS[var].get(t, ()))
                active = [mi for mi, m in enumerate(INTEGRATION_MEMBERS)
                          if m not in excluded]
            mean_err = np.mean([error_fn(var, gi, mi, MLAT, MLON)
                                for mi in active], axis=0)
            mean_field = nr_field(var, MLAT, MLON) + mean_err
            sq = (mean_field - obs) ** 2
            out["ensmean_rmse"][vi, gi] = np.sqrt(np.mean(sq[support]))
            for k in range(mwr_cache.N_RINGS):
                rmask = support & (masks["ring"] == k)
                if np.any(rmask):
                    out["radial"][vi, gi, k] = np.sqrt(np.mean(sq[rmask]))
            if var == "T2":
                out["maps"][vi, gi] = mwr_cache._interp_squared_error(
                    masks["x"][masks["t2_base"]], masks["y"][masks["t2_base"]],
                    sq[masks["t2_base"]])
            else:
                orig = masks["tsk_orig"]
                n_orig = int(orig.sum())
                sq_full = np.full(n_orig, np.nan)
                common_in_orig = support[orig]
                sq_full[common_in_orig] = sq[orig][common_in_orig]
                out["maps"][vi, gi] = mwr_cache._interp_squared_error(
                    masks["x"][orig], masks["y"][orig], sq_full)
    return out


def run_ensmean(root: Path, ocean_dir: Path, out_dir: Path,
                workers: int = 1) -> tuple[str, list]:
    calls: list = []
    with mock.patch.object(plot_rmse, "read_fields", wraps=plot_rmse.read_fields) as rf:
        with redirect_stdout(io.StringIO()) as buf:
            mwr_ensmean.main([
                "--root", str(root), "--ocean-dir", str(ocean_dir),
                "--out-dir", str(out_dir), "--workers", str(workers)])
        calls = [(Path(c.args[0]), tuple(c.args[1])) for c in rf.call_args_list]
    return buf.getvalue(), calls


class SyntheticEnsmeanIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root_path = Path(cls.tmp.name)
        cls._stack = contextlib.ExitStack()
        cls.addClassCleanup(cls._stack.close)
        cls._stack.enter_context(mock.patch.object(
            plot_rmse, "MEMBERS", INTEGRATION_MEMBERS))
        cls._stack.enter_context(mock.patch.object(
            mwr_cache, "expected_times", return_value=INTEGRATION_TIMES))
        paths = build_fixture(cls.root_path, error_field, INTEGRATION_TIMES)
        cls.root_dir = paths["root"]
        cls.ocean_dir = paths["ocean_dir"]
        cls.out_dir = paths["out_dir"]
        cls.first_run_output, cls.first_run_calls = run_ensmean(
            cls.root_dir, cls.ocean_dir, cls.out_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_shapes_metadata_and_area_matches_old_cache(self):
        cache_dir = self.out_dir / "cache"
        self.assertEqual(
            sorted(p.name for p in cache_dir.glob("*.npz")),
            ["0300.npz", "0600.npz", "0830.npz", "0900.npz"])
        self.assertEqual(
            sorted(p.name for p in self.out_dir.iterdir()), ["cache"])
        for t in INTEGRATION_TIMES:
            tname = plot_rmse.wrf_time_name(t)
            new = load_cache(cache_dir, t)
            old = load_cache(self.ocean_dir / "cache", t)
            self.assertEqual(set(new), set(mwr_ensmean.CACHE_KEYS))
            self.assertEqual(mwr_cache._scalar_str(new["time"]), tname)
            self.assertEqual(new["ensmean_rmse"].shape, (2, 6))
            self.assertEqual(new["radial"].shape, (2, 6, 15))
            self.assertEqual(new["maps"].shape, (2, 6, 101, 101))
            np.testing.assert_array_equal(
                new["ensmean_rmse"], old["metrics"][:, :, 0])
            meta = cache_meta(new)
            old_meta = cache_meta(old)
            self.assertEqual(meta["cache_version"], mwr_ensmean.ENSMEAN_CACHE_VERSION)
            self.assertEqual(meta["time"], tname)
            self.assertEqual(meta["variables"], ["T2", "TSK"])
            self.assertEqual(meta["groups"], [list(g) for g in mwr_cache.GROUPS])
            self.assertEqual(meta["members"], INTEGRATION_MEMBERS)
            self.assertEqual(meta["support"], old_meta["support"])
            self.assertEqual(meta["inputs"], old_meta["inputs"])
            self.assertEqual(meta["ocean_cache"],
                             mwr_cache._file_signature([self.ocean_dir / "cache" /
                                                        f"{t.strftime('%H%M')}.npz"]))
            self.assertEqual(
                meta["csv_inputs"],
                mwr_cache._file_signature([
                    self.ocean_dir / "t2_rmse_timeseries.csv",
                    self.ocean_dir / "tsk_rmse_timeseries.csv"]))
            expected = expected_arrays(self.root_dir, self.ocean_dir, t, error_field)
            np.testing.assert_allclose(
                new["ensmean_rmse"], expected["ensmean_rmse"],
                rtol=1e-5, atol=1e-4)
            if t == datetime(2018, 9, 10, 8, 30):
                self.assertEqual(meta["excluded_members"],
                                 {"T2": ["033", "048"], "TSK": ["033"]})
                self.assertEqual(meta["n_members"], {"T2": 2, "TSK": 3})
            else:
                self.assertEqual(meta["excluded_members"], {"T2": [], "TSK": []})
                self.assertEqual(meta["n_members"], {"T2": 4, "TSK": 4})

    def test_radial_and_maps_match_mean_field_not_member_mean(self):
        for t in INTEGRATION_TIMES:
            new = load_cache(self.out_dir / "cache", t)
            old = load_cache(self.ocean_dir / "cache", t)
            expected = expected_arrays(self.root_dir, self.ocean_dir, t, error_field)
            np.testing.assert_allclose(
                new["radial"], expected["radial"],
                rtol=1e-5, atol=1e-4, equal_nan=True)
            np.testing.assert_allclose(
                new["maps"], expected["maps"],
                rtol=1e-5, atol=5e-4, equal_nan=True)
            for vi in range(len(mwr_cache.VARIABLES)):
                self.assertFalse(np.allclose(
                    new["radial"][vi], old["radial"][vi], equal_nan=True))
                self.assertFalse(np.allclose(
                    new["maps"][vi], old["maps"][vi], equal_nan=True))

    def test_common_ocean_land_and_t2_unaffected(self):
        t = MEMBER_LAND_TIME
        new = load_cache(self.out_dir / "cache", t)
        old = load_cache(self.ocean_dir / "cache", t)
        new_meta = cache_meta(new)
        old_meta = cache_meta(old)
        self.assertEqual(old_meta["support"],
                         {"n_original": old_meta["support"]["n_original"],
                          "n_common": old_meta["support"]["n_original"] - 1,
                          "removed": 1, "mode": "recompute"})
        self.assertEqual(new_meta["support"], old_meta["support"])
        masks = expected_masks(self.root_dir, self.ocean_dir, t)
        idx = MEMBER_LAND_IDX
        self.assertTrue(masks["t2_base"][idx])
        self.assertTrue(masks["tsk_orig"][idx])
        self.assertFalse(masks["tsk_support"][idx])
        x_km, y_km = masks["x"][idx], masks["y"][idx]
        iy = int(np.argmin(np.abs(mwr_cache.MAP_AXIS_KM - y_km)))
        ix = int(np.argmin(np.abs(mwr_cache.MAP_AXIS_KM - x_km)))
        for gi in range(len(mwr_cache.GROUPS)):
            self.assertTrue(np.isnan(new["maps"][1, gi, iy, ix]))
            self.assertTrue(np.isfinite(new["maps"][0, gi, iy, ix]))
        expected = expected_arrays(self.root_dir, self.ocean_dir, t, error_field)
        np.testing.assert_allclose(
            new["maps"][0], expected["maps"][0], rtol=1e-5, atol=5e-4, equal_nan=True)
        np.testing.assert_allclose(
            new["maps"][1], expected["maps"][1], rtol=1e-5, atol=5e-4, equal_nan=True)

        t_nr = NR_LAND_TIME
        masks_nr = expected_masks(self.root_dir, self.ocean_dir, t_nr)
        self.assertGreater(int(masks_nr["tsk_orig"].sum()),
                           int(masks_nr["tsk_support"].sum()))
        self.assertFalse(np.any(masks_nr["tsk_support"] & ~masks_nr["nr_ocean"]))
        self.assertTrue(np.any(masks_nr["t2_base"] & ~masks_nr["tsk_support"]))
        new_nr = load_cache(self.out_dir / "cache", t_nr)
        expected_nr = expected_arrays(self.root_dir, self.ocean_dir, t_nr, error_field)
        np.testing.assert_allclose(
            new_nr["radial"][0], expected_nr["radial"][0],
            rtol=1e-5, atol=1e-4, equal_nan=True)
        np.testing.assert_allclose(
            new_nr["maps"][0], expected_nr["maps"][0],
            rtol=1e-5, atol=5e-4, equal_nan=True)

    def test_0830_exclusions_and_member_reads_masks_prior_paths(self):
        modes = {
            "2018-09-10_03:00:00": ("10_00_00", 0, "reuse"),
            "2018-09-10_06:00:00": ("10_03_00", 1, "recompute"),
            "2018-09-10_08:30:00": ("10_06_00", None, "recompute"),
            "2018-09-10_09:00:00": ("10_06_00", 0, "reuse"),
        }
        for t in INTEGRATION_TIMES:
            tname = plot_rmse.wrf_time_name(t)
            cycle, removed, mode = modes[tname]
            meta = cache_meta(load_cache(self.out_dir / "cache", t))
            old_meta = cache_meta(load_cache(self.ocean_dir / "cache", t))
            self.assertEqual(meta["source_cycle"], cycle)
            self.assertEqual(meta["support"]["mode"], mode)
            if removed is not None:
                self.assertEqual(meta["support"]["removed"], removed)
            self.assertEqual(meta["inputs"], old_meta["inputs"])
            path_names = [Path(entry[0]) for entry in meta["inputs"]]
            self.assertTrue(any(p.name == f"wrfout_d02_{tname}" and
                                "NR_wrfout" in p.parts for p in path_names))
            for p in path_names:
                if "NR_wrfout" not in p.parts:
                    self.assertIn(cycle, p.parts)

        by_time = {}
        for t in INTEGRATION_TIMES:
            tname = plot_rmse.wrf_time_name(t)
            nr_calls = [(p, v) for p, v in self.first_run_calls
                        if p.name == f"wrfout_d02_{tname}"
                        and "NR_wrfout" in p.parts]
            self.assertEqual(len(nr_calls), 1)
            self.assertEqual(nr_calls[0][1], ("T2", "TSK", "LANDMASK"))
            member_calls = [(p, v) for p, v in self.first_run_calls
                            if p.name == f"wrfout_d02_{tname}"
                            and "NR_wrfout" not in p.parts]
            by_time[tname] = member_calls
            counts = Counter(str(p) for p, _ in member_calls)
            self.assertTrue(all(n == 1 for n in counts.values()))
        self.assertEqual(len(by_time["2018-09-10_03:00:00"]), 6 * 4)
        self.assertEqual(len(by_time["2018-09-10_06:00:00"]), 6 * 4)
        self.assertEqual(len(by_time["2018-09-10_09:00:00"]), 6 * 4)
        self.assertEqual(len(by_time["2018-09-10_08:30:00"]), 6 * 3)

        for tname in ("2018-09-10_03:00:00", "2018-09-10_09:00:00"):
            for path, variables in by_time[tname]:
                self.assertEqual(set(variables), {"T2", "TSK"})
                self.assertNotIn("LANDMASK", variables)
        for tname in ("2018-09-10_06:00:00", "2018-09-10_08:30:00"):
            for path, variables in by_time[tname]:
                self.assertIn("LANDMASK", variables)
                if tname == "2018-09-10_06:00:00":
                    self.assertEqual(set(variables), {"T2", "TSK", "LANDMASK"})

        at_0830 = by_time["2018-09-10_08:30:00"]
        self.assertFalse(any("/033/" in str(p) for p, _ in at_0830))
        calls_048 = [(p, v) for p, v in at_0830 if "/048/" in str(p)]
        self.assertEqual(len(calls_048), 6)
        for path, variables in calls_048:
            self.assertEqual(variables, ("TSK", "LANDMASK"))
        calls_034 = [(p, v) for p, v in at_0830 if "/034/" in str(p)]
        self.assertEqual(len(calls_034), 6)
        for path, variables in calls_034:
            self.assertEqual(variables, ("T2", "TSK", "LANDMASK"))

        # 08:30 T2 excludes 048; TSK keeps it.
        t = datetime(2018, 9, 10, 8, 30)
        new = load_cache(self.out_dir / "cache", t)
        no_048 = expected_arrays(
            self.root_dir, self.ocean_dir, t, error_field,
            member_override={("T2", gi): [1, 3] for gi in range(6)})
        with_048 = expected_arrays(
            self.root_dir, self.ocean_dir, t, error_field,
            member_override={("T2", gi): [1, 2, 3] for gi in range(6)})
        np.testing.assert_allclose(
            new["ensmean_rmse"][0], no_048["ensmean_rmse"][0], rtol=1e-5, atol=1e-4)
        self.assertFalse(np.allclose(
            new["ensmean_rmse"][0], with_048["ensmean_rmse"][0], atol=1e-3))
        with_tsk_048 = expected_arrays(
            self.root_dir, self.ocean_dir, t, error_field,
            member_override={("TSK", gi): [1, 2, 3] for gi in range(6)})
        no_tsk_048 = expected_arrays(
            self.root_dir, self.ocean_dir, t, error_field,
            member_override={("TSK", gi): [1, 3] for gi in range(6)})
        np.testing.assert_allclose(
            new["ensmean_rmse"][1], with_tsk_048["ensmean_rmse"][1],
            rtol=1e-5, atol=1e-4)
        self.assertFalse(np.allclose(
            new["ensmean_rmse"][1], no_tsk_048["ensmean_rmse"][1], atol=1e-3))

    def test_resume_hits_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            mtimes = {p.name: p.stat().st_mtime_ns
                      for p in (out_copy / "cache").glob("*.npz")}
            text, calls = run_ensmean(self.root_dir, self.ocean_dir, out_copy)
            self.assertEqual(calls, [])
            self.assertEqual(text.count(": hit"), len(INTEGRATION_TIMES))
            self.assertEqual(
                mtimes, {p.name: p.stat().st_mtime_ns
                         for p in (out_copy / "cache").glob("*.npz")})

            path = out_copy / "cache" / "0600.npz"
            arrays = load_cache(out_copy / "cache", MEMBER_LAND_TIME)
            meta = cache_meta(arrays)
            meta["cache_version"] = "stale"
            arrays["metadata"] = np.array(json.dumps(meta))
            mwr_cache.save_cache_atomic(path, arrays)
            text, calls = run_ensmean(self.root_dir, self.ocean_dir, out_copy)
            self.assertIn("Done 2018-09-10_06:00:00 (2/4): computed", text)
            self.assertEqual(text.count(": hit"), len(INTEGRATION_TIMES) - 1)
            self.assertTrue(calls)
            self.assertTrue(all(
                p.name == f"wrfout_d02_{plot_rmse.wrf_time_name(MEMBER_LAND_TIME)}"
                for p, _ in calls))
            for _, variables in calls:
                self.assertIn("LANDMASK", variables)

    def test_parallel_partial_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_copy = Path(tmp) / "out"
            shutil.copytree(self.out_dir, out_copy)
            (out_copy / "cache" / "0830.npz").unlink()
            with redirect_stdout(io.StringIO()) as buf:
                mwr_ensmean.main([
                    "--root", str(self.root_dir), "--ocean-dir", str(self.ocean_dir),
                    "--out-dir", str(out_copy), "--workers", "2"])
            text = buf.getvalue()
            self.assertEqual(text.count(": computed"), 1)
            self.assertEqual(text.count(": hit"), len(INTEGRATION_TIMES) - 1)
            self.assertIn("Done 2018-09-10_08:30:00 (3/4): computed", text)
            self.assertTrue((out_copy / "cache" / "0830.npz").is_file())

    def test_old_cache_validation_rejects_bad_metadata_and_signature(self):
        cases = [
            ("input signature", "input signature",
             lambda m: m["inputs"][0].__setitem__(1, m["inputs"][0][1] + 1)),
            ("group order", "group order",
             lambda m: m.__setitem__("groups", list(reversed(m["groups"])))),
            ("n_members", "n_members",
             lambda m: m["n_members"].__setitem__("T2", m["n_members"]["T2"] + 1)),
            ("excluded", "excluded_members",
             lambda m: m["excluded_members"].__setitem__("T2", ["034"])),
            ("time", "metadata time",
             lambda m: m.__setitem__("time", "2018-09-10_00:00:00")),
            ("support", "support",
             lambda m: m["support"].__setitem__("removed", 5)),
            ("cache_version", "cache_version",
             lambda m: m.__setitem__("cache_version", "old")),
            ("source_cycle", "source_cycle",
             lambda m: m.__setitem__("source_cycle", "99_99_99")),
            ("center", "center",
             lambda m: m["center"].__setitem__(0, m["center"][0] + 1.0)),
            ("land_epsilon", "land_epsilon",
             lambda m: m.__setitem__("land_epsilon", 0.0)),
        ]
        for name, pattern, mutate in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                ocean_copy = Path(tmp) / "ocean"
                shutil.copytree(self.ocean_dir, ocean_copy)
                arrays = load_cache(ocean_copy / "cache", datetime(2018, 9, 10, 3, 0))
                meta = cache_meta(arrays)
                mutate(meta)
                arrays["metadata"] = np.array(json.dumps(meta))
                mwr_cache.save_cache_atomic(
                    ocean_copy / "cache" / "0300.npz", arrays)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, pattern):
                        mwr_ensmean.main([
                            "--root", str(self.root_dir), "--ocean-dir", str(ocean_copy),
                            "--out-dir", str(Path(tmp) / "out"), "--workers", "1"])

    def test_old_metrics_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ocean_copy = Path(tmp) / "ocean"
            shutil.copytree(self.ocean_dir, ocean_copy)
            path = ocean_copy / "cache" / "0300.npz"
            arrays = load_cache(ocean_copy / "cache", datetime(2018, 9, 10, 3, 0))
            arrays["metrics"] = arrays["metrics"].copy()
            arrays["metrics"][0, 0, 0] += 1e-3
            mwr_cache.save_cache_atomic(path, arrays)
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Ensemble-mean RMSE mismatch"):
                    mwr_ensmean.main([
                        "--root", str(self.root_dir), "--ocean-dir", str(ocean_copy),
                        "--out-dir", str(Path(tmp) / "out"), "--workers", "1"])
            self.assertFalse((Path(tmp) / "out" / "cache" / "0300.npz").exists())

    def test_cli_rejects_overlapping_dirs(self):
        for out_dir in (self.ocean_dir, self.ocean_dir / "cache"):
            with self.subTest(out_dir=str(out_dir)):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        mwr_ensmean.main([
                            "--root", str(self.root_dir),
                            "--ocean-dir", str(self.ocean_dir),
                            "--out-dir", str(out_dir), "--workers", "1"])


class CancellationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root_path = Path(cls.tmp.name)
        cls.times = (datetime(2018, 9, 10, 3, 0), datetime(2018, 9, 10, 8, 30))
        cls._stack = contextlib.ExitStack()
        cls.addClassCleanup(cls._stack.close)
        cls._stack.enter_context(mock.patch.object(
            plot_rmse, "MEMBERS", INTEGRATION_MEMBERS))
        cls._stack.enter_context(mock.patch.object(
            mwr_cache, "expected_times", return_value=cls.times))
        paths = build_fixture(cls.root_path, cancellation_error, cls.times)
        cls.root_dir = paths["root"]
        cls.ocean_dir = paths["ocean_dir"]
        cls.out_dir = paths["out_dir"]
        run_ensmean(cls.root_dir, cls.ocean_dir, cls.out_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_opposite_member_errors_cancel_before_squaring(self):
        for t in self.times:
            new = load_cache(self.out_dir / "cache", t)
            old = load_cache(self.ocean_dir / "cache", t)
            expected = expected_arrays(
                self.root_dir, self.ocean_dir, t, cancellation_error)
            self.assertTrue(np.all(old["member_rmse"] > 0.3))
            self.assertTrue(np.all(new["ensmean_rmse"] < 1e-3))
            self.assertTrue(np.all(old["metrics"][:, :, 0] < 1e-3))
            np.testing.assert_allclose(
                new["radial"], expected["radial"],
                rtol=1e-4, atol=1e-3, equal_nan=True)
            np.testing.assert_allclose(
                new["maps"], expected["maps"],
                rtol=1e-4, atol=1e-3, equal_nan=True)
            finite_radial = new["radial"][np.isfinite(new["radial"])]
            finite_maps = new["maps"][np.isfinite(new["maps"])]
            self.assertTrue(np.all(np.abs(finite_radial) < 1e-3))
            self.assertTrue(np.all(np.abs(finite_maps) < 1e-3))


if __name__ == "__main__":
    unittest.main()
