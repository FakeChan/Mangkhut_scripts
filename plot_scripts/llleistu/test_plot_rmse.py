#!/usr/bin/env python3
"""Synthetic tests for plot_rmse.evaluate_time and plotting helpers."""
from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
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


def write_nc(path, lat, lon, hfx, psfc=None, fill=None, fields=None):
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
        for name, arr in (fields or {}).items():
            nc.createVariable(name, "f4", ("Time", "south_north", "west_east"), **kw)[0] = arr


class PlotRmseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write_nr(plane(NR_LAT, NR_LON))

    def write_nr(self, hfx, fields=None):
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        write_nc(plot_rmse.nr_file(self.root, TIME), NR_LAT, NR_LON, hfx, psfc=psfc, fields=fields)

    def write_member(self, exp, filt, member, hfx, fill=None, fields=None):
        write_nc(plot_rmse.member_file(self.root, exp, filt, member, TIME), MLAT, MLON, hfx,
                 fill=fill, fields=fields)

    def write_nr_dual(self):
        base = plane(NR_LAT, NR_LON)
        self.write_nr(base, fields={"TSK": base, "T2": base})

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

    def test_dual_variable_tsk_t2_prior_cycle(self):
        self.write_nr_dual()
        biases = {
            ("oceanAssim0Run0", "EAKF"): (2.0, 5.0),
            ("oceanAssim0Run0", "QCF_RHF"): (4.0, 1.0),
            ("oceanAssim0Run1", "EAKF"): (1.0, 8.0),
            ("oceanAssim0Run1", "QCF_RHF"): (3.0, 2.0),
            ("oceanAssim1Run1", "EAKF"): (6.0, 4.0),
            ("oceanAssim1Run1", "QCF_RHF"): (2.0, 9.0),
        }
        base = plane(MLAT, MLON)
        t_name = "2018-09-10_03:00:00"
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                tsk_b, t2_b = biases[(exp, filt)]
                fields = {"TSK": base + tsk_b, "T2": base + t2_b}
                for mem in ("001", "002"):
                    self.write_member(exp, filt, mem, np.zeros_like(base), fields=fields)
                    decoy = (self.root / exp / filt / "wrfout" / "10_03_00" / mem
                             / f"wrfout_d02_{t_name}")
                    write_nc(decoy, MLAT, MLON, np.zeros_like(base),
                             fields={"TSK": base + tsk_b + 500.0, "T2": base + t2_b + 1000.0})
                    self.assertTrue(decoy.exists())
                self.assertEqual(
                    plot_rmse.member_file(self.root, exp, filt, "001", TIME),
                    self.root / exp / filt / "wrfout" / "10_00_00" / "001" / f"wrfout_d02_{t_name}")
        for hour, cycle in ((6, "10_03_00"), (9, "10_06_00")):
            t = datetime(2018, 9, 10, hour, 0)
            self.assertEqual(
                plot_rmse.member_file(self.root, "e", "EAKF", "001", t),
                self.root / "e" / "EAKF" / "wrfout" / cycle / "001"
                / f"wrfout_d02_2018-09-10_{hour:02d}:00:00")
        with patch.object(plot_rmse, "MEMBERS", ["001", "002"]):
            results = plot_rmse.evaluate_time_variables(self.root, TIME, ("TSK", "T2"))
        self.assertEqual(set(results), {"TSK", "T2"})
        for var, idx in (("TSK", 0), ("T2", 1)):
            recs = {(r["experiment"], r["filter"]): r for r in results[var]}
            self.assertEqual(len(recs), 6)
            base_rmse = biases[plot_rmse.BASELINE][idx]
            for key, r in recs.items():
                expected = biases[key][idx]
                self.assertEqual(r["source_cycle"], "10_00_00", msg=f"{var} {key}")
                self.assertEqual(r["time"], t_name, msg=f"{var} {key}")
                self.assertEqual(r["n_members"], 2, msg=f"{var} {key}")
                self.assertAlmostEqual(r["rmse_k"], expected, delta=0.01, msg=f"{var} {key}")
                self.assertAlmostEqual(r["baseline_rmse_k"], base_rmse, delta=0.01, msg=f"{var} {key}")
                self.assertAlmostEqual(r["improvement_percent"],
                                       (base_rmse - expected) / base_rmse * 100.0,
                                       delta=0.01, msg=f"{var} {key}")
        self.assertAlmostEqual(
            next(r["rmse_k"] for r in results["TSK"]
                 if (r["experiment"], r["filter"]) == plot_rmse.BASELINE), 2.0, delta=0.01)
        self.assertAlmostEqual(
            next(r["rmse_k"] for r in results["T2"]
                 if (r["experiment"], r["filter"]) == plot_rmse.BASELINE), 5.0, delta=0.01)

    def test_main_tsk_t2_generates_four_pngs_two_csvs(self):
        self.write_nr_dual()
        base = plane(MLAT, MLON)
        fields = {"TSK": base + 1.0, "T2": base + 2.0}
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                self.write_member(exp, filt, "001", np.zeros_like(base), fields=fields)
                self.write_member(exp, filt, "002", np.zeros_like(base), fields=fields)
        out_dir = self.root / "out"
        argv = ["plot_rmse.py", "--root", str(self.root), "--out-dir", str(out_dir),
                "--variables", "TSK", "T2"]
        with patch.object(plot_rmse, "build_times", return_value=[TIME]), \
                patch.object(plot_rmse, "MEMBERS", ["001", "002"]), \
                patch.object(sys, "argv", argv), \
                redirect_stdout(io.StringIO()):
            plot_rmse.main()
        pngs = sorted(p.name for p in out_dir.glob("*.png"))
        csvs = sorted(p.name for p in out_dir.glob("*.csv"))
        self.assertEqual(csvs, ["t2_rmse_timeseries.csv", "tsk_rmse_timeseries.csv"])
        self.assertEqual(pngs, ["t2_rmse_absolute.png", "t2_rmse_relative.png",
                                "tsk_rmse_absolute.png", "tsk_rmse_relative.png"])
        for name, expected in (("tsk_rmse_timeseries.csv", 1.0), ("t2_rmse_timeseries.csv", 2.0)):
            with open(out_dir / name, newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6, msg=name)
            self.assertAlmostEqual(float(rows[0]["rmse_k"]), expected, delta=0.01, msg=name)

    def test_exclude_member_pair_only_001_and_default_strict(self):
        other = datetime(2018, 9, 10, 6, 0)
        psfc = 101000.0 + 1000.0 * ((NR_LAT - CLAT) ** 2 + (NR_LON - CLON) ** 2)
        write_nc(plot_rmse.nr_file(self.root, other), NR_LAT, NR_LON,
                 plane(NR_LAT, NR_LON), psfc=psfc)
        base = plane(MLAT, MLON)
        biases = {
            ("oceanAssim0Run0", "EAKF"): 2.0,
            ("oceanAssim0Run0", "QCF_RHF"): 3.0,
            ("oceanAssim0Run1", "EAKF"): 4.0,
            ("oceanAssim0Run1", "QCF_RHF"): 5.0,
            ("oceanAssim1Run1", "EAKF"): 6.0,
            ("oceanAssim1Run1", "QCF_RHF"): 7.0,
        }
        for exp in plot_rmse.EXPERIMENTS:
            for filt in plot_rmse.FILTERS:
                b = biases[(exp, filt)]
                for t, b2 in ((TIME, 30.0), (other, 10.0)):
                    write_nc(plot_rmse.member_file(self.root, exp, filt, "001", t),
                             MLAT, MLON, base + b)
                    write_nc(plot_rmse.member_file(self.root, exp, filt, "002", t),
                             MLAT, MLON, base + b + b2)
        with patch.object(plot_rmse, "MEMBERS", ["001", "002"]):
            exclude = plot_rmse.parse_exclude_member_at(["2018-09-10_03:00:00=002"])
            recs = plot_rmse.evaluate_time(self.root, TIME, exclude.get(TIME, ()))
            other_recs = plot_rmse.evaluate_time(self.root, other, exclude.get(other, ()))
        base_rmse = biases[plot_rmse.BASELINE]
        recs = {(r["experiment"], r["filter"]): r for r in recs}
        self.assertEqual(len(recs), 6)
        for key, r in recs.items():
            self.assertEqual(r["n_members"], 1, msg=str(key))
            self.assertEqual(r["excluded_members"], "002", msg=str(key))
            self.assertAlmostEqual(r["rmse_w_m2"], biases[key], delta=0.01, msg=str(key))
            self.assertAlmostEqual(r["baseline_rmse_w_m2"], base_rmse, delta=0.01, msg=str(key))
            self.assertAlmostEqual(r["improvement_percent"],
                                   (base_rmse - biases[key]) / base_rmse * 100.0,
                                   delta=0.01, msg=str(key))
        other_recs = {(r["experiment"], r["filter"]): r for r in other_recs}
        self.assertEqual(len(other_recs), 6)
        for key, r in other_recs.items():
            self.assertEqual(r["n_members"], 2, msg=str(key))
            self.assertEqual(r["excluded_members"], "", msg=str(key))
            self.assertAlmostEqual(r["rmse_w_m2"], biases[key] + 5.0, delta=0.01, msg=str(key))
            self.assertAlmostEqual(r["baseline_rmse_w_m2"], base_rmse + 5.0, delta=0.01, msg=str(key))
        plot_rmse.member_file(self.root, *plot_rmse.BASELINE, "002", TIME).unlink()
        with patch.object(plot_rmse, "MEMBERS", ["001", "002"]):
            with self.assertRaises(FileNotFoundError):
                plot_rmse.evaluate_time(self.root, TIME)


if __name__ == "__main__":
    unittest.main()
