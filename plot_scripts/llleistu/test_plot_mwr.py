#!/usr/bin/env python3
"""Synthetic tests for plot_mwr.py (18-time CSV + self-contained NPZ contract)."""
from __future__ import annotations

import contextlib
import io
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_mwr as pm

BASE_RMSE = {
    "T2": (4.0, 3.0, 3.2, 2.2, 2.5, 2.0),
    "TSK": (2.0, 2.5, 3.0, 2.0, 1.5, 2.2),
}
FIG1_SIGNS = {
    ("T2", "filter_gain", "NC"): 1, ("T2", "filter_gain", "WC"): 1,
    ("T2", "filter_gain", "SC"): 1, ("T2", "wc_gain", "EAKF"): 1,
    ("T2", "wc_gain", "QCF_RHF"): 1, ("T2", "sc_gain", "EAKF"): 1,
    ("T2", "sc_gain", "QCF_RHF"): 1,
    ("TSK", "filter_gain", "NC"): -1, ("TSK", "filter_gain", "WC"): 1,
    ("TSK", "filter_gain", "SC"): -1, ("TSK", "wc_gain", "EAKF"): -1,
    ("TSK", "wc_gain", "QCF_RHF"): 1, ("TSK", "sc_gain", "EAKF"): 1,
    ("TSK", "sc_gain", "QCF_RHF"): -1,
}
FIG24_SIGNS = {
    ("T2", "filter_gain"): 1, ("T2", "wc_gain"): 1, ("T2", "sc_gain"): 1,
    ("TSK", "filter_gain"): -1, ("TSK", "wc_gain"): -1, ("TSK", "sc_gain"): 1,
}
CELL_A = (50, 50)  # missing at 3 times -> 15/18 valid -> excluded
CELL_B = (50, 60)  # missing at 2 times -> 16/18 valid -> included


def create_synthetic_dataset(csv_dir: Path, cache_dir: Path) -> None:
    csv_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for var in pm.VARIABLES:
        rows = []
        for t_idx, time_str in enumerate(pm.EXPECTED_TIME_STRS):
            scale = 1.0 + 0.01 * t_idx
            for g_idx, group in enumerate(pm.GROUP_SPECS):
                rows.append({
                    "time": time_str,
                    "experiment": group["experiment"],
                    "filter": group["filter"],
                    "rmse_k": BASE_RMSE[var][g_idx] * scale,
                })
        pd.DataFrame(rows).to_csv(csv_dir / pm.CSV_NAMES[var], index=False)

    y_km, x_km = np.meshgrid(pm.MAP_CENTERS_KM, pm.MAP_CENTERS_KM, indexing="ij")
    radius = np.hypot(x_km, y_km)
    disk = radius <= 150.0
    base_maps = np.empty((2, 6, 101, 101), dtype=float)
    for v_idx, var in enumerate(pm.VARIABLES):
        for g_idx in range(6):
            values = (
                BASE_RMSE[var][g_idx]
                + 0.05 * (g_idx + 1) * (1.0 - radius / 150.0)
                + 0.01 * (g_idx + 1) * np.cos(np.deg2rad(2.0 * x_km))
            )
            base_maps[v_idx, g_idx] = np.where(disk, values, np.nan)
    rings = np.arange(15, dtype=float)

    for t_idx, (t, time_str) in enumerate(zip(pm.EXPECTED_TIMES, pm.EXPECTED_TIME_STRS)):
        scale = 1.0 + 0.01 * t_idx
        member_rmse = np.array(
            [[BASE_RMSE[var][g] * scale for g in range(6)] for var in pm.VARIABLES],
            dtype=float,
        )
        metrics = np.empty((2, 6, 3), dtype=float)
        metrics[:, :, 0] = 0.90 * member_rmse
        metrics[:, :, 1] = 0.25 + 0.01 * np.arange(6)[None, :] + 0.002 * t_idx
        metrics[:, :, 2] = 0.45 * member_rmse + 0.05
        radial = np.empty((2, 6, 15), dtype=float)
        for v_idx, var in enumerate(pm.VARIABLES):
            for g_idx in range(6):
                radial[v_idx, g_idx] = (
                    BASE_RMSE[var][g_idx] + 0.04 * (g_idx + 1) * rings / 6.0
                ) * scale
        maps = base_maps * scale
        if t_idx in (0, 1, 2):
            maps[:, :, CELL_A[0], CELL_A[1]] = np.nan
        if t_idx in (0, 1):
            maps[:, :, CELL_B[0], CELL_B[1]] = np.nan
        np.savez(
            cache_dir / pm.cache_filename(t),
            time=np.array(time_str),
            metrics=metrics,
            radial=radial,
            maps=maps.astype(np.float32),
            member_rmse=member_rmse,
        )


def expected_pair_reduction(values, pairs) -> float:
    return float(np.mean([values[control] - values[target] for control, target in pairs]))


class PlotMwrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.csv_dir = cls.root / "csv"
        cls.cache_dir = cls.root / "cache"
        create_synthetic_dataset(cls.csv_dir, cls.cache_dir)
        cls.csv_lookup, cls.cache = pm.load_inputs(cls.csv_dir, cls.cache_dir)
        cls.fig1 = pm.compute_fig1_table(cls.csv_lookup)
        cls.fig2_values, cls.fig2 = pm.compute_fig2(cls.cache)
        cls.fig3 = pm.compute_fig3_table(cls.cache)
        cls.fig4_reduction, cls.fig4_counts = pm.compute_fig4(cls.cache)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_contract_constants_and_times(self):
        self.assertEqual(len(pm.EXPECTED_TIMES), 18)
        self.assertEqual(pm.EXPECTED_TIME_STRS[0], "2018-09-10_00:30:00")
        self.assertEqual(pm.EXPECTED_TIME_STRS[-1], "2018-09-10_09:00:00")
        self.assertEqual(pm.cache_filename(pm.EXPECTED_TIMES[0]), "0030.npz")
        self.assertEqual(pm.cache_filename(pm.EXPECTED_TIMES[-1]), "0900.npz")
        self.assertEqual(np.allclose(np.diff(pm.TIME_HOURS), 0.5), True)
        self.assertEqual([g["name"] for g in pm.GROUP_SPECS], [
            "NC-EAKF", "NC-QCF_RHF", "WC-EAKF", "WC-QCF_RHF",
            "SC-EAKF", "SC-QCF_RHF",
        ])
        self.assertEqual([g["experiment"] for g in pm.GROUP_SPECS[:2]],
                         ["oceanAssim0Run0", "oceanAssim0Run0"])
        self.assertEqual([g["experiment"] for g in pm.GROUP_SPECS[2:4]],
                         ["oceanAssim0Run1", "oceanAssim0Run1"])
        self.assertEqual([g["experiment"] for g in pm.GROUP_SPECS[4:]],
                         ["oceanAssim1Run1", "oceanAssim1Run1"])
        self.assertEqual(pm.GROUP_COLORS[0], pm.EXP_COLORS["6mem_oceanAssim0Run0"])
        self.assertEqual(pm.GROUP_COLORS[2], pm.EXP_COLORS["6mem_oceanAssim0Run1"])
        self.assertEqual(pm.GROUP_COLORS[4], pm.EXP_COLORS["6mem_oceanAssim1Run1"])
        self.assertEqual(pm.GROUP_LINESTYLES[0], pm.FILTER_LINESTYLES["EAKF"])
        self.assertEqual(pm.GROUP_LINESTYLES[1], pm.FILTER_LINESTYLES["QCF_RHF"])
        self.assertEqual(pm.GROUP_MARKERS[0], pm.FILTER_MARKERS["EAKF"])
        self.assertEqual(pm.GROUP_MARKERS[1], pm.FILTER_MARKERS["QCF_RHF"])
        for hour in pm.PRIOR_HOURS:
            self.assertTrue(pm.is_prior_hour(hour))
        for hour in (0.5, 2.0, 4.0, 6.5, 8.0):
            self.assertFalse(pm.is_prior_hour(hour))
        self.assertEqual(len(pm.MAP_CENTERS_KM), 101)
        self.assertEqual(len(pm.MAP_EDGES_KM), 102)
        self.assertEqual(len(pm.RADIAL_EDGES_KM), 16)
        self.assertEqual(len(pm.TIME_EDGES_HOUR), 19)

    def test_cache_shapes_and_crosscheck(self):
        for time_str in pm.EXPECTED_TIME_STRS:
            data = self.cache[time_str]
            self.assertEqual(data["metrics"].shape, (2, 6, 3))
            self.assertEqual(data["radial"].shape, (2, 6, 15))
            self.assertEqual(data["maps"].shape, (2, 6, 101, 101))
            self.assertEqual(data["member_rmse"].shape, (2, 6))
        # CSV group order maps onto cache group order.
        for t_idx, time_str in enumerate(pm.EXPECTED_TIME_STRS):
            scale = 1.0 + 0.01 * t_idx
            for v_idx, var in enumerate(pm.VARIABLES):
                for g_idx, group in enumerate(pm.GROUP_SPECS):
                    key = (time_str, group["experiment"], group["filter"])
                    self.assertAlmostEqual(
                        self.csv_lookup[var][key],
                        BASE_RMSE[var][g_idx] * scale, places=6,
                    )
                    self.assertAlmostEqual(
                        self.cache[time_str]["member_rmse"][v_idx, g_idx],
                        BASE_RMSE[var][g_idx] * scale, places=6,
                    )
        # Swapped groups in cache are rejected.
        bad_cache = dict(self.cache)
        entry = dict(bad_cache[pm.EXPECTED_TIME_STRS[0]])
        bad_rmse = entry["member_rmse"].copy()
        bad_rmse[:, [0, 1]] = bad_rmse[:, [1, 0]]
        entry["member_rmse"] = bad_rmse
        bad_cache[pm.EXPECTED_TIME_STRS[0]] = entry
        with self.assertRaisesRegex(ValueError, "member_rmse mismatch"):
            pm.cross_check_cache(bad_cache, self.csv_lookup)

    def test_csv_validation_errors(self):
        path = self.csv_dir / pm.CSV_NAMES["T2"]
        original = pd.read_csv(path, dtype={"time": str})
        frame = original.copy()
        frame = frame.drop(index=0)
        bad = self.root / "bad_missing.csv"
        frame.to_csv(bad, index=False)
        with self.assertRaises(ValueError):
            pm.load_rmse_csv(bad)

        frame = original.copy()
        frame.loc[0, "time"] = "2018-09-10_00:00:00"
        bad = self.root / "bad_time.csv"
        frame.to_csv(bad, index=False)
        with self.assertRaises(ValueError):
            pm.load_rmse_csv(bad)

        frame = pd.concat([original, original.iloc[[0]]], ignore_index=True)
        bad = self.root / "bad_dup.csv"
        frame.to_csv(bad, index=False)
        with self.assertRaises(ValueError):
            pm.load_rmse_csv(bad)

        frame = original.copy()
        frame.loc[0, "rmse_k"] = np.nan
        bad = self.root / "bad_nan.csv"
        frame.to_csv(bad, index=False)
        with self.assertRaises(ValueError):
            pm.load_rmse_csv(bad)

        frame = original.copy()
        frame.loc[0, "filter"] = "UNKNOWN"
        bad = self.root / "bad_group.csv"
        frame.to_csv(bad, index=False)
        with self.assertRaises(ValueError):
            pm.load_rmse_csv(bad)

    def test_cache_validation_errors(self):
        good = self.cache[pm.EXPECTED_TIME_STRS[0]]
        base = {
            "time": np.array(pm.EXPECTED_TIME_STRS[0]),
            "metrics": good["metrics"],
            "radial": good["radial"],
            "maps": good["maps"],
            "member_rmse": good["member_rmse"],
        }
        path = self.root / "0030.npz"
        for key in ("metrics", "radial", "maps", "member_rmse"):
            bad = dict(base)
            bad[key] = np.zeros((1, 1))
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, "shape"):
                pm.load_cache_file(path, pm.EXPECTED_TIME_STRS[0])
        bad = dict(base)
        bad["time"] = np.array("2018-09-10_00:00:00")
        np.savez(path, **bad)
        with self.assertRaisesRegex(ValueError, "time"):
            pm.load_cache_file(path, pm.EXPECTED_TIME_STRS[0])
        bad = dict(base)
        del bad["maps"]
        np.savez(path, **bad)
        with self.assertRaisesRegex(ValueError, "missing arrays"):
            pm.load_cache_file(path, pm.EXPECTED_TIME_STRS[0])
        bad = dict(base)
        bad["metrics"] = good["metrics"].copy()
        bad["metrics"][0, 0, 0] = np.nan
        np.savez(path, **bad)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pm.load_cache_file(path, pm.EXPECTED_TIME_STRS[0])

    def test_fig1_signs_formula_and_order(self):
        self.assertEqual(len(self.fig1), 18 * 2 * (3 + 2 + 2))
        self.assertEqual(list(self.fig1.columns), [
            "time", "hour_utc", "variable", "column", "contrast", "series",
            "control_group", "target_group", "control_rmse_k", "target_rmse_k",
            "reduction_percent", "is_prior",
        ])
        self.assertEqual(self.fig1["is_prior"].sum(), 3 * 2 * 7)
        for (var, contrast, series), sign in FIG1_SIGNS.items():
            sub = self.fig1[(self.fig1["variable"] == var)
                            & (self.fig1["contrast"] == contrast)
                            & (self.fig1["series"] == series)]
            self.assertEqual(len(sub), 18, msg=f"{var} {contrast} {series}")
            values = sub["reduction_percent"].to_numpy()
            self.assertTrue(np.isfinite(values).all())
            if sign > 0:
                self.assertTrue((values > 0).all(), msg=f"{var} {contrast} {series}")
            else:
                self.assertTrue((values < 0).all(), msg=f"{var} {contrast} {series}")
        row = self.fig1[(self.fig1["variable"] == "T2")
                        & (self.fig1["contrast"] == "wc_gain")
                        & (self.fig1["series"] == "EAKF")].iloc[0]
        self.assertEqual(row["control_group"], "NC-EAKF")
        self.assertEqual(row["target_group"], "WC-EAKF")
        self.assertAlmostEqual(
            row["reduction_percent"],
            100.0 * (row["control_rmse_k"] - row["target_rmse_k"]) / row["control_rmse_k"],
        )
        row = self.fig1[(self.fig1["variable"] == "T2")
                        & (self.fig1["contrast"] == "filter_gain")
                        & (self.fig1["series"] == "NC")].iloc[0]
        self.assertEqual(row["control_group"], "NC-EAKF")
        self.assertEqual(row["target_group"], "NC-QCF_RHF")
        row = self.fig1[(self.fig1["variable"] == "TSK")
                        & (self.fig1["contrast"] == "sc_gain")
                        & (self.fig1["series"] == "QCF_RHF")].iloc[0]
        self.assertEqual(row["control_group"], "WC-QCF_RHF")
        self.assertEqual(row["target_group"], "SC-QCF_RHF")
        self.assertEqual(set(self.fig1[self.fig1["column"] == 1]["series"]),
                         {"NC", "WC", "SC"})
        self.assertEqual(set(self.fig1[self.fig1["column"] == 2]["series"]),
                         {"EAKF", "QCF_RHF"})

    def test_fig2_signs_formula_and_bins(self):
        self.assertEqual(len(self.fig2), 18 * 2 * 3 * 15)
        self.assertEqual(self.fig2_values.shape, (2, 3, 18, 15))
        self.assertEqual(self.fig2["is_prior"].sum(), 3 * 2 * 3 * 15)
        for (var, contrast), sign in FIG24_SIGNS.items():
            sub = self.fig2[(self.fig2["variable"] == var)
                            & (self.fig2["contrast"] == contrast)]
            values = sub["reduction_k"].to_numpy()
            if sign > 0:
                self.assertTrue((values > 0).all(), msg=f"{var} {contrast}")
            else:
                self.assertTrue((values < 0).all(), msg=f"{var} {contrast}")
        radii = self.fig2[["radius_min_km", "radius_max_km"]].drop_duplicates()
        self.assertEqual(list(radii["radius_min_km"]), list(np.arange(0, 150, 10)))
        self.assertEqual(list(radii["radius_max_km"]), list(np.arange(10, 160, 10)))
        # Exact contrast check on first time/variable for each column.
        time_str = pm.EXPECTED_TIME_STRS[0]
        for c_idx, contrast in enumerate(pm.CONTRASTS):
            radial = self.cache[time_str]["radial"][0]
            expected = expected_pair_reduction(radial[:, 0], contrast["pairs"])
            self.assertAlmostEqual(self.fig2_values[0, c_idx, 0, 0], expected, places=10)
            row = self.fig2[(self.fig2["time"] == time_str)
                            & (self.fig2["variable"] == "T2")
                            & (self.fig2["contrast"] == contrast["key"])
                            & (self.fig2["radius_min_km"] == 0.0)].iloc[0]
            self.assertAlmostEqual(row["reduction_k"], expected, places=10)

    def test_fig3_metrics_and_groups(self):
        self.assertEqual(len(self.fig3), 18 * 2 * 6)
        self.assertEqual(list(self.fig3.columns), [
            "time", "hour_utc", "variable", "group", "coupling", "experiment",
            "filter", "ensemble_mean_rmse_k", "rms_spread_k", "crps_k", "is_prior",
        ])
        self.assertEqual(self.fig3["is_prior"].sum(), 3 * 2 * 6)
        self.assertEqual(list(self.fig3["group"].drop_duplicates()),
                         [g["name"] for g in pm.GROUP_SPECS])
        time_str = pm.EXPECTED_TIME_STRS[3]
        for v_idx, var in enumerate(pm.VARIABLES):
            for g_idx, group in enumerate(pm.GROUP_SPECS):
                row = self.fig3[(self.fig3["time"] == time_str)
                                & (self.fig3["variable"] == var)
                                & (self.fig3["group"] == group["name"])].iloc[0]
                for m_idx, col in enumerate(pm.METRIC_COLUMNS):
                    self.assertAlmostEqual(
                        row[col], self.cache[time_str]["metrics"][v_idx, g_idx, m_idx]
                    )

    def test_fig4_composite_threshold_signs_and_counts(self):
        self.assertEqual(self.fig4_reduction.shape, (2, 3, 101, 101))
        self.assertEqual(self.fig4_counts.shape, (2, 3, 101, 101))
        self.assertEqual(self.fig4_counts.dtype, np.int16)
        # Cell A has 15/18 valid times, cell B has 16/18; disk edge has 0.
        self.assertTrue((self.fig4_counts[:, :, CELL_A[0], CELL_A[1]] == 15).all())
        self.assertTrue(np.isnan(self.fig4_reduction[:, :, CELL_A[0], CELL_A[1]]).all())
        self.assertTrue((self.fig4_counts[:, :, CELL_B[0], CELL_B[1]] == 16).all())
        self.assertTrue(np.isfinite(self.fig4_reduction[:, :, CELL_B[0], CELL_B[1]]).all())
        self.assertTrue((self.fig4_counts[:, :, 0, 0] == 0).all())
        self.assertTrue(np.isnan(self.fig4_reduction[:, :, 0, 0]).all())
        self.assertEqual(int(self.fig4_counts.max()), 18)
        for (var, contrast), sign in FIG24_SIGNS.items():
            v_idx = pm.VARIABLES.index(var)
            c_idx = [c["key"] for c in pm.CONTRASTS].index(contrast)
            panel = self.fig4_reduction[v_idx, c_idx]
            finite = panel[np.isfinite(panel)]
            self.assertGreater(finite.size, 0)
            if sign > 0:
                self.assertTrue((finite > 0).all(), msg=f"{var} {contrast}")
            else:
                self.assertTrue((finite < 0).all(), msg=f"{var} {contrast}")
        # Exact equal-time composite at cell B (valid times 2..17) for T2/filter.
        v_idx, c_idx = 0, 0
        pairs = pm.CONTRASTS[c_idx]["pairs"]
        iy, ix = CELL_B
        per_time = []
        for time_str in pm.EXPECTED_TIME_STRS[2:]:
            maps = self.cache[time_str]["maps"][v_idx]
            pair_vals = [maps[control][iy, ix] - maps[target][iy, ix]
                         for control, target in pairs]
            per_time.append(np.mean(pair_vals))
        self.assertAlmostEqual(
            self.fig4_reduction[v_idx, c_idx, iy, ix],
            float(np.mean(per_time)), places=5,
        )

    def test_color_limit_cmap_and_ticks(self):
        vals = np.array([np.nan, 0.0, 1.0, -2.0, 100.0, np.inf])
        limit = pm.symmetric_color_limit(vals, 98.0)
        self.assertGreater(limit, 0.0)
        self.assertLessEqual(limit, 100.0)
        self.assertEqual(pm.symmetric_color_limit(np.array([np.nan])), 1.0)
        self.assertEqual(pm.symmetric_color_limit(np.zeros(4)), 1.0)
        self.assertEqual(pm.format_colorbar_tick(0.0), "0")
        self.assertNotEqual(pm.format_colorbar_tick(0.0123), "")
        cmap = pm.DIVERGING_CMAP
        self.assertEqual(cmap.name, "RdBu")
        self.assertGreater(cmap(1.0)[2], cmap(1.0)[0])  # positive -> blue
        self.assertGreater(cmap(0.0)[0], cmap(0.0)[2])  # negative -> red
        center = cmap(0.5)
        self.assertGreater(min(center[:3]), 0.9)  # white zero
        self.assertEqual(pm.MIN_VALID_TIMES, 16)

    def test_main_outputs_tables_figures_and_plot_structure(self):
        out_dir = self.root / "out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        captured = []
        orig_save = pm.save_figure

        def spy_save(fig, out_dir_arg, stem):
            captured.append((stem, fig, out_dir_arg))
            return orig_save(fig, out_dir_arg, stem)

        argv = ["plot_mwr.py", "--csv-dir", str(self.csv_dir),
                "--cache-dir", str(self.cache_dir), "--out-dir", str(out_dir)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(pm, "save_figure", spy_save), \
                contextlib.redirect_stdout(io.StringIO()):
            pm.main()

        pngs = sorted(p.name for p in out_dir.glob("*.png"))
        pdfs = sorted(p.name for p in out_dir.glob("*.pdf"))
        csvs = sorted(p.name for p in out_dir.glob("*.csv"))
        npzs = sorted(p.name for p in out_dir.glob("*.npz"))
        self.assertEqual(pngs, [
            "fig1_contributions.png", "fig2_radius_time.png",
            "fig3_ensemble.png", "fig4_spatial.png",
        ])
        self.assertEqual([n[:-4] for n in pngs], [n[:-4] for n in pdfs])
        self.assertEqual(csvs, [
            "fig1_contributions.csv", "fig2_radius_time.csv",
            "fig3_ensemble.csv", "fig4_spatial_summary.csv",
        ])
        self.assertEqual(npzs, ["fig4_spatial_composites.npz"])

        for name in pngs:
            path = out_dir / name
            self.assertGreater(path.stat().st_size, 50000, msg=name)
            header = path.read_bytes()[:24]
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", header[16:24])
            self.assertGreater(width, 2500, msg=name)
            self.assertGreater(height, 1700, msg=name)
        for name in pdfs:
            path = out_dir / name
            self.assertGreater(path.stat().st_size, 20000, msg=name)
            self.assertEqual(path.read_bytes()[:4], b"%PDF")

        # Table contents / shapes.
        fig1_csv = pd.read_csv(out_dir / "fig1_contributions.csv")
        fig2_csv = pd.read_csv(out_dir / "fig2_radius_time.csv")
        fig3_csv = pd.read_csv(out_dir / "fig3_ensemble.csv")
        fig4_csv = pd.read_csv(out_dir / "fig4_spatial_summary.csv")
        self.assertEqual(len(fig1_csv), len(self.fig1))
        self.assertEqual(len(fig2_csv), len(self.fig2))
        self.assertEqual(len(fig3_csv), len(self.fig3))
        self.assertEqual(len(fig4_csv), 6)
        self.assertTrue((fig4_csv["color_limit_k2"] > 0).all())
        self.assertEqual(int(fig4_csv["n_valid_times_max"].iloc[0]), 18)
        with np.load(out_dir / "fig4_spatial_composites.npz", allow_pickle=False) as npz:
            self.assertEqual(npz["mse_reduction_k2"].shape, (2, 3, 101, 101))
            self.assertEqual(npz["n_valid_times"].shape, (2, 3, 101, 101))
            self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_A[0], CELL_A[1]]), 15)
            self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_B[0], CELL_B[1]]), 16)
            self.assertEqual(list(npz["variables"]), ["T2", "TSK"])
            self.assertEqual(list(npz["contrast_keys"]),
                             [c["key"] for c in pm.CONTRASTS])
            self.assertEqual(int(npz["min_valid_times"]), 16)
            self.assertEqual(int(npz["total_times"]), 18)
            self.assertTrue(np.allclose(
                npz["color_limits_k2"],
                fig4_csv["color_limit_k2"].to_numpy().reshape(2, 3), rtol=1e-12,
            ))

        # Inspect the four figures before closing.
        self.assertEqual([stem for stem, _, _ in captured], [
            "fig1_contributions", "fig2_radius_time",
            "fig3_ensemble", "fig4_spatial",
        ])
        from matplotlib.collections import QuadMesh

        for stem, fig, _ in captured:
            main_axes = fig.axes[:6]
            self.assertEqual(len(main_axes), 6, msg=stem)
            labels = []
            for ax in main_axes:
                labels.extend(t.get_text() for t in ax.texts
                              if t.get_text().startswith("(") and len(t.get_text()) == 3)
            self.assertEqual(labels, ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"], msg=stem)
            if stem != "fig4_spatial":
                for ax in main_axes[3:]:
                    self.assertEqual(
                        [t.get_text() for t in ax.get_xticklabels()],
                        ["01", "03", "05", "07", "09"], msg=stem,
                    )
            if stem == "fig1_contributions":
                self.assertEqual(len(fig.axes), 6)
                for col_idx, contrast in enumerate(pm.CONTRASTS):
                    ax = main_axes[col_idx]
                    self.assertEqual(ax.get_title(), contrast["line_title"])
                    legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
                    self.assertEqual(legend_labels, list(contrast["line_labels"]))
            elif stem == "fig2_radius_time":
                self.assertEqual(len(fig.axes), 12)
                for col_idx, contrast in enumerate(pm.CONTRASTS):
                    self.assertEqual(main_axes[col_idx].get_title(),
                                     contrast["column_title"])
                for ax in main_axes:
                    meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
                    self.assertEqual(len(meshes), 1)
                    mesh = meshes[0]
                    self.assertAlmostEqual(mesh.norm.vmin, -mesh.norm.vmax)
                    self.assertTrue(mesh.get_rasterized())
                    self.assertEqual(mesh.cmap.name, "RdBu")
                for cax in fig.axes[6:]:
                    self.assertIn("RMSE reduction (K)", cax.get_xlabel())
                prior_count = sum(1 for ax in main_axes for t in ax.texts
                                  if t.get_text() == "prior")
                self.assertEqual(prior_count, 18)
            elif stem == "fig3_ensemble":
                self.assertEqual(len(fig.axes), 6)
                self.assertEqual(len(fig.legends), 1)
                self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()],
                                 [g["name"] for g in pm.GROUP_SPECS])
                for col_idx, title in enumerate(pm.METRIC_TITLES):
                    self.assertEqual(main_axes[col_idx].get_title(), title)
                prior_count = sum(1 for ax in main_axes[3:] for t in ax.texts
                                  if t.get_text() == "prior")
                self.assertEqual(prior_count, 9)
            elif stem == "fig4_spatial":
                self.assertEqual(len(fig.axes), 12)
                for col_idx, contrast in enumerate(pm.CONTRASTS):
                    self.assertEqual(main_axes[col_idx].get_title(),
                                     contrast["column_title"])
                for ax in main_axes:
                    meshes = [c for c in ax.collections if isinstance(c, QuadMesh)]
                    self.assertEqual(len(meshes), 1)
                    mesh = meshes[0]
                    self.assertAlmostEqual(mesh.norm.vmin, -mesh.norm.vmax)
                    self.assertTrue(mesh.get_rasterized())
                    self.assertEqual(mesh.cmap.name, "RdBu")
                    self.assertEqual(ax.get_aspect(), 1.0)
                    self.assertGreaterEqual(len(ax.get_lines()), 4)
                for cax in fig.axes[6:]:
                    self.assertIn("reduction (K", cax.get_xlabel())


if __name__ == "__main__":
    unittest.main()
