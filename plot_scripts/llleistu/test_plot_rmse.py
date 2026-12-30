#!/usr/bin/env python3
"""Synthetic tests for plot_rmse.evaluate_time and plotting helpers."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_rmse

TIME = datetime(2018, 9, 10, 3, 0)
CLAT, CLON = 20.0, 120.0
NR_LAT, NR_LON = np.meshgrid(np.arange(18.0, 22.001, 0.25), np.arange(118.0, 122.001, 0.25), indexing="ij")
MLAT, MLON = np.meshgrid(np.arange(18.125, 22.0, 0.25), np.arange(118.125, 122.0, 0.25), indexing="ij")
DIST_MEM = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)


def plane(lat, lon):
    return 100.0 + 10.0 * (lon - CLON) + 20.0 * (lat - CLAT)


def write_nc(path, lat, lon, hfx, psfc=None, fill=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", None)
        nc.createDimension("south_north", lat.shape[0])
        nc.createDimension("west_east", lat.shape[1])
        for name, arr in (("XLAT", lat), ("XLONG", lon)):
            nc.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = arr
        kw = {} if fill is None else {"fill_value": fill}
        nc.createVariable("HFX", "f4", ("Time", "south_north", "west_east"), **kw)[0] = hfx
        if psfc is not None:
            nc.createVariable("PSFC", "f4", ("Time", "south_north", "west_east"))[0] = psfc


class PlotRmseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write_nr(plane(NR_LAT, NR_LON))

    def write_nr(self, hfx):
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        write_nc(plot_rmse.nr_file(self.root, TIME), NR_LAT, NR_LON, hfx, psfc=psfc)

    def write_member(self, exp, filt, member, hfx, fill=None):
        write_nc(plot_rmse.member_file(self.root, exp, filt, member, TIME), MLAT, MLON, hfx, fill=fill)

    def write_all(self, b1=0.0, b2=0.0, overrides=None):
        base = plane(MLAT, MLON)
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                c1, c2 = (overrides or {}).get((exp, filt), (b1, b2))
                self.write_member(exp, filt, "001", base + c1)
                self.write_member(exp, filt, "002", base + c2)

    def evaluate(self):
        with patch.object(plot_rmse, "MEMBERS", ["001", "002"]):
            recs = plot_rmse.evaluate_time(self.root, TIME)
        return {(r["experiment"], r["filter"]): r for r in recs}

    def test_planar_interpolation_two_members(self):
        self.write_all(3.0, 3.0)
        recs = self.evaluate()
        self.assertEqual(len(recs), 6)
        for key, r in recs.items():
            self.assertEqual(r["n_members"], 2)
            self.assertAlmostEqual(r["rmse_w_m2"], 3.0, delta=0.01, msg=str(key))
            self.assertAlmostEqual(r["center_lat"], CLAT)
            self.assertAlmostEqual(r["center_lon"], CLON)
            self.assertAlmostEqual(r["center_pressure"], 101000.0)

    def test_inner_radius_filter(self):
        outside = DIST_MEM > plot_rmse.INNER_RADIUS_KM
        self.assertTrue(outside.any() and (~outside).any())
        self.write_all(np.where(outside, 1e4, 0.0), 0.0)
        for key, r in self.evaluate().items():
            self.assertAlmostEqual(r["rmse_w_m2"], 0.0, delta=0.01, msg=str(key))
            self.assertAlmostEqual(r["mean_points"], int((~outside).sum()), delta=0.01, msg=str(key))

    def test_opposite_bias_member_mean(self):
        self.write_all(5.0, -5.0)
        for key, r in self.evaluate().items():
            self.assertAlmostEqual(r["rmse_w_m2"], 5.0, delta=0.01, msg=str(key))
            self.assertEqual(r["n_members"], 2)

    def test_baseline_positive_negative_improvement(self):
        mags = {("oceanAssim0Run0", "EAKF"): 10.0, ("oceanAssim0Run0", "QCF_RHF"): 5.0,
                ("oceanAssim0Run1", "EAKF"): 5.0, ("oceanAssim0Run1", "QCF_RHF"): 8.0,
                ("oceanAssim1Run1", "EAKF"): 20.0, ("oceanAssim1Run1", "QCF_RHF"): 15.0}
        self.write_all(overrides={k: (v, -v) for k, v in mags.items()})
        recs = self.evaluate()
        for key, r in recs.items():
            self.assertAlmostEqual(r["baseline_rmse_w_m2"], 10.0, delta=0.01, msg=str(key))
            expect = (10.0 - mags[key]) / 10.0 * 100.0
            self.assertAlmostEqual(r["improvement_percent"], expect, delta=0.01, msg=str(key))
        self.assertAlmostEqual(recs[("oceanAssim1Run1", "EAKF")]["improvement_percent"], -100.0)
        self.assertAlmostEqual(recs[("oceanAssim0Run0", "QCF_RHF")]["improvement_percent"], 50.0)

    def test_zero_baseline_nan_improvement(self):
        self.write_nr(np.zeros_like(NR_LAT))
        zeros, fives = np.zeros_like(MLAT), np.full_like(MLAT, 5.0)
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                val = zeros if (exp, filt) == plot_rmse.BASELINE else fives
                self.write_member(exp, filt, "001", val)
                self.write_member(exp, filt, "002", val)
        recs = self.evaluate()
        for key, r in recs.items():
            self.assertEqual(r["baseline_rmse_w_m2"], 0.0, msg=str(key))
            self.assertTrue(np.isnan(r["improvement_percent"]), msg=str(key))
        self.assertAlmostEqual(recs[("oceanAssim0Run0", "EAKF")]["rmse_w_m2"], 0.0, delta=0.01)
        self.assertAlmostEqual(recs[("oceanAssim0Run1", "EAKF")]["rmse_w_m2"], 5.0, delta=0.01)

    def test_fill_value_nan_and_zero_valid_points(self):
        base, fill = plane(MLAT, MLON), -9999.0
        idx = tuple(np.argwhere(DIST_MEM <= plot_rmse.INNER_RADIUS_KM)[0])
        hfx = base + 4.0
        hfx[idx] = fill
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                self.write_member(exp, filt, "001", hfx, fill=fill)
                self.write_member(exp, filt, "002", base + 4.0)
        for key, r in self.evaluate().items():
            self.assertAlmostEqual(r["rmse_w_m2"], 4.0, delta=0.01, msg=str(key))
        self.write_member("oceanAssim1Run1", "QCF_RHF", "002", np.full_like(base, fill), fill=fill)
        with self.assertRaisesRegex(ValueError, "No valid HFX grid points"):
            self.evaluate()

    def test_cycle_boundary(self):
        cd = plot_rmse.cycle_dir_for_time
        self.assertEqual(cd(datetime(2018, 9, 10, 0, 0)), "10_00_00")
        self.assertEqual(cd(datetime(2018, 9, 10, 2, 30)), "10_00_00")
        self.assertEqual(cd(datetime(2018, 9, 10, 3, 0)), "10_00_00")
        self.assertEqual(cd(datetime(2018, 9, 10, 3, 1)), "10_03_00")
        self.assertEqual(cd(datetime(2018, 9, 10, 6, 0)), "10_03_00")
        self.assertEqual(cd(datetime(2018, 9, 11, 0, 0)), "10_21_00")
        path = plot_rmse.member_file(self.root, "e", "EAKF", "001", datetime(2018, 9, 10, 3, 0))
        self.assertEqual(path, self.root / "e/EAKF/wrfout/10_00_00/001/wrfout_d02_2018-09-10_03:00:00")

    def test_colors_linestyles_markers(self):
        self.assertEqual(plot_rmse.exp_color("oceanAssim0Run0"), "#0072B2")
        self.assertEqual(plot_rmse.exp_color("oceanAssim0Run1"), "#D55E00")
        self.assertEqual(plot_rmse.exp_color("oceanAssim1Run1"), "#009E73")
        self.assertEqual(plot_rmse.exp_color("unknown"), "#555555")
        self.assertEqual(len({plot_rmse.exp_color(e) for e in plot_rmse.EXPERIMENTS}), 3)
        self.assertEqual(plot_rmse.FILTER_LINESTYLES, {"EAKF": "-", "QCF_RHF": (0, (5, 2))})
        self.assertEqual(plot_rmse.FILTER_MARKERS, {"EAKF": "o", "QCF_RHF": "s"})
        for filt in plot_rmse.FILTERS:
            self.assertIn(filt, plot_rmse.FILTER_LINESTYLES)
            self.assertIn(filt, plot_rmse.FILTER_MARKERS)


if __name__ == "__main__":
    unittest.main()
