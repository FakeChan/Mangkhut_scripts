#!/usr/bin/env python3
"""Unit tests for plot_intensity.py (synthetic NetCDF, mocked wrf)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_intensity as pi


def write_nc(path: Path, u10, v10, psfc, skip=()):
    u10, v10, psfc = (np.asarray(a, dtype=float) for a in (u10, v10, psfc))
    ny, nx = psfc.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", 1)
        nc.createDimension("south_north", ny)
        nc.createDimension("west_east", nx)
        for name, arr in {"U10": u10, "V10": v10, "PSFC": psfc}.items():
            if name not in skip:
                nc.createVariable(
                    name, "f8", ("Time", "south_north", "west_east"))[0] = arr
        nc.createDimension("bottom_top", 1)
        for name in pi.VERTICAL_VARS:
            if name not in skip:
                nc.createVariable(
                    name, "f8", ("Time", "bottom_top", "south_north", "west_east")
                )[0] = 0.0


def fake_wrf(slp):
    wrf = type("Wrf", (), {"getvar": staticmethod(
        lambda nc, name, **kw: np.ma.array(slp))})
    return mock.patch.dict(sys.modules, {"wrf": wrf})


class PlotIntensityTests(unittest.TestCase):
    def test_slp_diagnostic_not_psfc_and_same_grid_wind(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nr.nc"
            psfc = np.full((4, 4), 101000.0)
            psfc[0, 0] = 100000.0  # PSFC minimum = 1000 hPa
            u10 = np.zeros((4, 4)); u10[0, 0] = 4.0
            v10 = np.zeros((4, 4)); v10[0, 0] = 3.0; v10[1, 1] = 4.2
            slp = np.full((1, 4, 4), 1005.0); slp[0, 2, 2] = 987.5
            write_nc(path, u10, v10, psfc)
            with fake_wrf(slp):
                min_slp, max_wind = pi.compute_intensities(path)
            self.assertAlmostEqual(min_slp, 987.5)
            self.assertAlmostEqual(max_wind, 5.0)  # hypot(4,3) > separate 4.2

    def test_missing_or_masked_data_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            psfc = np.full((2, 2), 100000.0)
            u10 = np.ones((2, 2)); u10[0, 0] = np.nan
            bad = Path(tmp) / "bad.nc"
            write_nc(bad, u10, np.ones((2, 2)), psfc)
            slp = np.full((1, 2, 2), 1000.0)
            with fake_wrf(slp):
                with self.assertRaisesRegex(ValueError, "invalid/masked U10"):
                    pi.compute_intensities(bad)
            missing = Path(tmp) / "missing.nc"
            write_nc(missing, np.ones((2, 2)), np.ones((2, 2)), psfc, skip=("T",))
            with fake_wrf(slp):
                with self.assertRaisesRegex(KeyError, "missing variable T"):
                    pi.compute_intensities(missing)

    def _run_eval(self, t, vals, excluded=()):
        root = Path("/synthetic_root")
        exp, filt = pi.EXPERIMENTS[0], pi.FILTERS[0]
        m1, m2 = pi.MEMBERS[0], pi.MEMBERS[1]
        paths = {Path(pi.nr_file(root, t)): vals["nr"],
                 Path(pi.member_file(root, exp, filt, m1, t)): vals["m1"],
                 Path(pi.member_file(root, exp, filt, m2, t)): vals["m2"]}
        seen = []

        def fake(path, full_slp):
            seen.append(Path(path))
            return paths[Path(path)]

        with mock.patch.multiple(pi, MEMBERS=(m1, m2),
                                 EXPERIMENTS=(exp,), FILTERS=(filt,)), \
             mock.patch.object(pi, "compute_intensities", side_effect=fake):
            rows = pi.evaluate_time(root, t, excluded, False)
        return rows, seen

    def test_opposite_signed_member_biases_average_before_abs(self):
        t = datetime(2018, 9, 10, 0, 30, 0)
        rows, seen = self._run_eval(
            t, {"nr": (1000.0, 50.0), "m1": (990.0, 40.0), "m2": (1010.0, 60.0)})
        self.assertEqual(len(seen), 3)
        row = rows[0]
        self.assertEqual(row["n_members"], 2)
        self.assertEqual(row["nr_min_slp_hpa"], 1000.0)
        self.assertEqual(row["nr_max_wind_ms"], 50.0)
        self.assertEqual(row["prior_mean_min_slp_hpa"], 1000.0)
        self.assertEqual(row["prior_mean_max_wind_ms"], 50.0)
        self.assertEqual(row["min_slp_signed_bias_hpa"], 0.0)
        self.assertEqual(row["min_slp_abs_bias_hpa"], 0.0)
        self.assertEqual(row["max_wind_signed_bias_ms"], 0.0)
        self.assertEqual(row["max_wind_abs_bias_ms"], 0.0)

    def test_exclude_member(self):
        t = datetime(2018, 9, 10, 0, 30, 0)
        vals = {"nr": (1000.0, 50.0), "m1": (990.0, 40.0), "m2": (1010.0, 60.0)}
        m2 = pi.MEMBERS[1]
        m2_path = Path(pi.member_file(Path("/synthetic_root"),
                                      pi.EXPERIMENTS[0], pi.FILTERS[0], m2, t))
        rows, seen = self._run_eval(t, vals, excluded=(m2,))
        self.assertNotIn(m2_path, seen)
        row = rows[0]
        self.assertEqual(row["n_members"], 1)
        self.assertEqual(row["excluded_members"], m2)
        self.assertEqual(row["prior_mean_min_slp_hpa"], 990.0)
        self.assertEqual(row["prior_mean_max_wind_ms"], 40.0)
        self.assertEqual(row["min_slp_signed_bias_hpa"], -10.0)
        self.assertEqual(row["min_slp_abs_bias_hpa"], 10.0)
        self.assertEqual(row["max_wind_signed_bias_ms"], -10.0)
        self.assertEqual(row["max_wind_abs_bias_ms"], 10.0)
        with self.assertRaises(ValueError):
            self._run_eval(t, vals, excluded=("999999",))

    def test_prior_cycle_paths_03_06_09(self):
        root = Path("/synthetic_root")
        exp, filt, mem = pi.EXPERIMENTS[0], pi.FILTERS[0], pi.MEMBERS[0]
        for hour, cycle in ((3, "10_00_00"), (6, "10_03_00"), (9, "10_06_00")):
            t = datetime(2018, 9, 10, hour, 0, 0)
            valid = pi.wrf_time_name(t)
            self.assertEqual(str(pi.cycle_dir_for_time(t)), cycle)
            member_path = Path(pi.member_file(root, exp, filt, mem, t))
            self.assertEqual(member_path.name, f"wrfout_d02_{valid}")
            self.assertEqual(member_path.parent.name, mem)
            self.assertEqual(member_path.parent.parent.name, cycle)
            nr_path = Path(pi.nr_file(root, t))
            self.assertTrue(nr_path.name.startswith("wrfout_d02_"))
            self.assertTrue(nr_path.name.endswith(valid))
            self.assertIn(valid, str(nr_path))
            self.assertNotIn(cycle, str(nr_path))

    def _rows_for_all_groups(self, t):
        base = {"time": pi.wrf_time_name(t), "source_cycle": pi.cycle_dir_for_time(t),
                "n_members": 50, "excluded_members": "",
                "nr_min_slp_hpa": 1000.0, "prior_mean_min_slp_hpa": 1001.0,
                "min_slp_signed_bias_hpa": 1.0, "min_slp_abs_bias_hpa": 1.0,
                "nr_max_wind_ms": 50.0, "prior_mean_max_wind_ms": 49.0,
                "max_wind_signed_bias_ms": -1.0, "max_wind_abs_bias_ms": 1.0}
        return [dict(base, experiment=exp, filter=filt)
                for exp in pi.EXPERIMENTS for filt in pi.FILTERS]

    def test_main_legend_six_groups_and_two_figures(self):
        t = datetime(2018, 9, 10, 0, 30, 0)
        t2 = datetime(2018, 9, 10, 1, 0, 0)
        captured = []
        orig_legend = pi.plt.Figure.legend

        def spy(self, handles, labels, **kwargs):
            captured.append(list(labels))
            return orig_legend(self, handles, labels, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with mock.patch.object(pi, "build_times", return_value=[t, t2]), \
                 mock.patch.object(pi, "evaluate_worker", side_effect=lambda job: (
                     pi.wrf_time_name(job[1]), self._rows_for_all_groups(job[1]))), \
                 mock.patch.object(pi.plt.Figure, "legend", spy), \
                 mock.patch.object(sys, "argv", ["plot_intensity.py", "--out-dir", str(out)]):
                pi.main()
            bias_png = out / "intensity_bias.png"
            abs_png = out / "intensity_abs_bias.png"
            self.assertTrue(bias_png.is_file() and bias_png.stat().st_size > 0)
            self.assertTrue(abs_png.is_file() and abs_png.stat().st_size > 0)
        expected = [f"{exp} / {filt}"
                    for exp in pi.EXPERIMENTS for filt in pi.FILTERS]
        self.assertEqual(len(expected), 6)
        self.assertEqual(len(captured), 2)
        for labels in captured:
            self.assertEqual(labels, expected)


if __name__ == "__main__":
    unittest.main()
