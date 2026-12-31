import csv
import tempfile
import unittest
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mwr_interface as mi

ROOT = Path("/tmp/fake_mangkhut_root")
T_FCST = datetime(2018, 9, 10, 0, 30)
T_0830 = datetime(2018, 9, 10, 8, 30)
CENTER = (10.5, 120.5)
NY = NX = 6
LAT_1D = np.linspace(10.0, 11.0, NY)
LON_1D = np.linspace(120.0, 121.0, NX)
LAT, LON = np.meshgrid(LAT_1D, LON_1D, indexing="ij")
TEST_MEMBERS = ("001", "002", "003")


def _fake_distance(lat, lon, clat, clon):
    dx = (lon - clon) * 111.0 * np.cos(np.deg2rad(clat))
    dy = (lat - clat) * 111.0
    return np.hypot(dx, dy)


def _fake_relative(lat, lon, clat, clon):
    dx = (lon - clon) * 111.0 * np.cos(np.deg2rad(clat))
    dy = (lat - clat) * 111.0
    return dx, dy


class _FakeVar:
    def __init__(self, data, fill_value=None):
        self.data = data
        self.ndim = np.ndim(data)
        self.shape = np.shape(data)
        self._FillValue = fill_value

    def __getitem__(self, index):
        return self.data[index]


class _FakeNC:
    def __init__(self, variables, opened=None, path=None):
        self.variables = {k: _FakeVar(v) for k, v in variables.items()}
        if opened is not None:
            opened.append(path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeInterp:
    calls = 0
    last_points = None
    last_values = None

    def __init__(self, points, values, fill_value=np.nan):
        type(self).calls += 1
        type(self).last_points = points
        type(self).last_values = values
        self.values = np.asarray(values)

    def __call__(self, x, y):
        nq = int(np.asarray(x).size)
        return np.tile(np.mean(self.values, axis=0), (nq, 1))


def _fields(group_index=0, member_index=0, is_nr=False):
    offset = 0.0 if is_nr else 0.1 * (group_index + 1) + 0.01 * member_index
    group_f = 0 if is_nr else group_index

    def full(val):
        return np.full((1, NY, NX), val, dtype=np.float64)

    lev_o = np.arange(mi.N_OCEAN)[:, None, None]
    om_tmp = (300.0 - 0.2 * lev_o + 0.5 * offset) * np.ones((1, NY, NX))
    om_depth = np.broadcast_to((np.arange(1, mi.N_OCEAN + 1) * 5.0)[:, None, None],
                               (mi.N_OCEAN, NY, NX))[None, ...].copy()
    lev_a = np.arange(mi.N_ATM)[:, None, None]
    t_pert = (-0.05 * lev_a + 0.01 * offset) * np.ones((1, NY, NX))
    qvapor = (0.01 - 0.0001 * lev_a) * np.ones((1, NY, NX))
    z_w = np.broadcast_to((np.arange(mi.N_ATM + 1) * 100.0)[:, None, None],
                          (mi.N_ATM + 1, NY, NX))[None, ...].copy()
    ph_half = 0.5 * 9.81 * z_w
    return {
        "XLAT": LAT[None, ...].copy(),
        "XLONG": LON[None, ...].copy(),
        "LANDMASK": np.zeros((1, NY, NX), dtype=np.float64),
        "OM_TMP": om_tmp,
        "OM_DEPTH": om_depth,
        "OM_ML": full(20.0 + offset),
        "TSK": full(300.0 + offset),
        "T2": full(295.0 + 0.5 * offset),
        "Q2": full(0.015 - 0.0001 * group_f),
        "U10": full(6.0 + 0.2 * group_f),
        "V10": full(8.0),
        "PSFC": full(101000.0),
        "PBLH": full(800.0 + offset),
        "HFX": full(20000.0 + 1000.0 * group_f),
        "LH": full(50.0 + 5.0 * group_f),
        "T": t_pert,
        "P": full(90000.0) * np.ones((mi.N_ATM, NY, NX))[None, ...],
        "PB": full(10000.0) * np.ones((mi.N_ATM, NY, NX))[None, ...],
        "QVAPOR": qvapor,
        "PH": ph_half,
        "PHB": ph_half.copy(),
    }


def _build_fake_data(t):
    data = {}
    cycle_hour, _ = mi._cycle_lead(t, "forecast")
    for gi, group in enumerate(mi.GROUPS):
        for mi_idx, member in enumerate(TEST_MEMBERS):
            path = mi._member_path(ROOT, t, "forecast", group, member, cycle_hour)
            data[str(path)] = _fields(gi, mi_idx, False)
    data[str(mi.plot_rmse.nr_file(ROOT, t))] = _fields(0, 0, True)
    return data


class TestHelpers(unittest.TestCase):
    def test_members_stages_and_humidity(self):
        self.assertEqual(len(mi.GROUPS), 4)
        self.assertEqual(mi.N_OCEAN, 12)
        self.assertEqual(mi.N_ATM, 17)
        self.assertEqual(len(mi.members_for(T_FCST, "forecast")), 50)
        excluded = mi.members_for(T_0830, "forecast")
        self.assertEqual(len(excluded), 48)
        self.assertNotIn("033", excluded)
        self.assertNotIn("048", excluded)
        self.assertEqual(mi.stages_for_time(datetime(2018, 9, 10, 3, 0)),
                         ("analysis", "forecast"))
        self.assertEqual(mi.stages_for_time(datetime(2018, 9, 10, 0, 0)),
                         ("analysis",))
        self.assertEqual(mi.stages_for_time(T_FCST), ("forecast",))
        tsk = np.array([300.0, 303.0])
        psfc = np.array([101000.0, 100000.0])
        qs = mi.saturation_specific_humidity(tsk, psfc)
        tc = tsk - 273.15
        es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
        expected = 0.98 * (0.62197 * es) / np.maximum(psfc - 0.37803 * es, 1.0)
        np.testing.assert_allclose(qs, expected)

    def test_clean_masked_fill_and_missing_limit(self):
        arr = np.ma.masked_array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            mask=[[False, True, False], [False, False, False]],
        )
        out = mi._clean(arr, fill_value=-9999.0)
        self.assertTrue(np.isnan(out[0, 1]))
        self.assertEqual(out[0, 0], 1.0)
        arr2 = np.array([1.0, -9999.0, 1.0e21, -1.0e21])
        out2 = mi._clean(arr2, fill_value=-9999.0)
        self.assertTrue(np.isnan(out2[1:]).all())


class TestComputeTime(unittest.TestCase):
    def _run_compute(self):
        data = _build_fake_data(T_FCST)
        opened = []
        stack = ExitStack()
        stack.enter_context(patch.object(
            mi, "Dataset", new=lambda path: _FakeNC(data[str(path)], opened, str(path))))
        stack.enter_context(patch.object(
            mi, "members_for", return_value=TEST_MEMBERS))
        stack.enter_context(patch.object(
            mi.plot_rmse, "read_nr_tc_center", return_value=CENTER))
        stack.enter_context(patch.object(
            mi.plot_rmse, "latlon_distance_km", side_effect=_fake_distance))
        stack.enter_context(patch.object(
            mi.mwr_cache, "relative_km", side_effect=_fake_relative))
        _FakeInterp.calls = 0
        stack.enter_context(patch.object(
            mi, "LinearNDInterpolator", new=_FakeInterp))
        with stack:
            result = mi.compute_time(ROOT, T_FCST)
        return result, opened

    def test_tables_and_interpolation_once(self):
        result, opened = self._run_compute()
        self.assertEqual(_FakeInterp.calls, 1)
        self.assertEqual(_FakeInterp.last_points.shape[1], 2)
        self.assertEqual(_FakeInterp.last_values.shape[1], 85)
        self.assertEqual(len(opened), 13)
        self.assertEqual(len(set(opened)), 13)
        self.assertEqual(len(result["bias"]), 4 * 5 * 6)
        self.assertEqual(len(result["flux"]), 5 * 2 * 8)
        self.assertEqual(len(result["ocean"]), 4 * 5 * 12)
        self.assertEqual(len(result["atm"]), 4 * 5 * 2 * 17)

        row = next(r for r in result["bias"]
                   if r["region"] == "all_0_150"
                   and r["coupling"] == "WC" and r["filter"] == "EAKF"
                   and r["variable"] == "TSK")
        self.assertEqual(row["npoints"], 36)
        self.assertEqual(row["n_members"], 3)
        self.assertTrue(np.isfinite(row["ens_mean"]))
        self.assertAlmostEqual(row["bias_sq"] + row["std_sq"], row["mse"])
        self.assertAlmostEqual(row["rmse"] ** 2, row["mse"])
        self.assertAlmostEqual(row["std"] ** 2, row["std_sq"])
        self.assertEqual(row["cycle"], 0)
        self.assertEqual(row["lead"], 0.5)

        counts = {r["region"]: r["npoints"] for r in result["bias"]
                  if r["coupling"] == "WC" and r["filter"] == "EAKF"
                  and r["variable"] == "TSK"}
        self.assertEqual(counts["all_0_150"], 36)
        self.assertEqual(counts["inner_0_40"] + counts["outer_40_150"], 36)
        self.assertLessEqual(counts["coldwake_40_150_ne"],
                             counts["coldwake_40_150_east"])
        self.assertLessEqual(counts["coldwake_40_150_east"],
                             counts["outer_40_150"])

        err = next(r for r in result["flux"]
                   if r["flux_var"] == "HFX" and r["region"] == "all_0_150"
                   and r["contrast"] == "ERR_WC_EAKF")
        self.assertTrue(np.isfinite(err["alpha"]))
        self.assertTrue(np.isnan(err["actual_rmse_diff"]))
        self.assertTrue(np.isnan(err["proxy_mse_diff"]))
        self.assertTrue(np.isnan(err["thermo_mse_diff"]))
        self.assertAlmostEqual(
            err["thermo_mse"] + err["dyn_mse"] + err["cross_mse"],
            err["proxy_rmse"] ** 2)

        pair = next(r for r in result["flux"]
                    if r["flux_var"] == "HFX" and r["region"] == "all_0_150"
                    and r["contrast"] == "SC_minus_WC_EAKF")
        self.assertTrue(np.isnan(pair["actual_rmse"]))
        self.assertTrue(np.isfinite(pair["actual_rmse_diff"]))
        self.assertAlmostEqual(
            pair["thermo_mse_diff"] + pair["dyn_mse_diff"] + pair["cross_mse_diff"],
            pair["proxy_mse_diff"])
        self.assertAlmostEqual(
            pair["thermo_mse"] + pair["dyn_mse"] + pair["cross_mse"],
            pair["proxy_rmse"] ** 2)

        ocean = result["ocean"][0]
        self.assertEqual(ocean["level"], 0)
        self.assertEqual(ocean["depth_m"], 5.0)
        self.assertTrue(np.isfinite(ocean["om_ml_mean"]))
        self.assertTrue(np.isfinite(ocean["nr_om_ml_mean"]))
        atm = result["atm"][0]
        self.assertEqual(atm["variable"], "T_phys")
        self.assertEqual(atm["level"], 0)
        self.assertEqual(atm["height_m"], 50.0)
        self.assertTrue(np.isfinite(atm["pblh_mean"]))

    def test_member_zero_finite_ocean_raises(self):
        data = _build_fake_data(T_FCST)
        cycle_hour, _ = mi._cycle_lead(T_FCST, "forecast")
        bad_path = mi._member_path(
            ROOT, T_FCST, "forecast", mi.GROUPS[0], "002", cycle_hour)
        bad = _fields(0, 1, False)
        bad["OM_TMP"] = np.full_like(bad["OM_TMP"], np.nan)
        data[str(bad_path)] = bad
        opened = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                mi, "Dataset",
                new=lambda path: _FakeNC(data[str(path)], opened, str(path))))
            stack.enter_context(patch.object(
                mi, "members_for", return_value=TEST_MEMBERS))
            stack.enter_context(patch.object(
                mi.plot_rmse, "read_nr_tc_center", return_value=CENTER))
            stack.enter_context(patch.object(
                mi.plot_rmse, "latlon_distance_km", side_effect=_fake_distance))
            stack.enter_context(patch.object(
                mi.mwr_cache, "relative_km", side_effect=_fake_relative))
            stack.enter_context(patch.object(
                mi, "LinearNDInterpolator", new=_FakeInterp))
            with self.assertRaises(ValueError):
                mi.compute_time(ROOT, T_FCST)


class TestCacheAndOutputs(unittest.TestCase):
    def test_cache_resume_force_and_cli_outputs(self):
        calls = []

        def fake_compute(root, t):
            calls.append(t)
            return {"bias": [], "flux": [], "ocean": [], "atm": []}

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            with patch.object(mi.mwr_pathway, "valid_times", return_value=[T_FCST]), \
                    patch.object(mi, "compute_time", side_effect=fake_compute):
                args = ["--root", str(ROOT), "--out-dir", td, "--workers", "1"]
                self.assertEqual(mi.main(args), 0)
                self.assertEqual(len(calls), 1)
                self.assertTrue((out_dir / "cache" / "0030.npz").exists())
                for name, columns in (
                    ("bias_std_timeseries.csv", mi.BIAS_COLUMNS),
                    ("flux_decomp_timeseries.csv", mi.FLUX_COLUMNS),
                    ("vertical_ocean_profiles.csv", mi.OCEAN_COLUMNS),
                    ("vertical_atm_profiles.csv", mi.ATM_COLUMNS),
                ):
                    with (out_dir / name).open(newline="") as handle:
                        header = next(csv.reader(handle))
                    self.assertEqual(tuple(header), columns)
                self.assertEqual(mi.main(args), 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(mi.main(args + ["--force"]), 0)
                self.assertEqual(len(calls), 2)
                self.assertFalse(any(out_dir.glob("*.tmp*")))


if __name__ == "__main__":
    unittest.main()
