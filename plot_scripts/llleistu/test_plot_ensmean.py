#!/usr/bin/env python3
"""Synthetic tests for plot_ensmean.py (ensemble-mean-field plots, joins, copies)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_ensmean as pme
import plot_mwr as pm

OLD_SENTINEL = 12345.678
BASE_SCORES = {
    "T2": (2.0, 1.5, 1.8, 1.2, 1.5, 1.0),
    "TSK (ocean)": (1.0, 1.2, 1.5, 1.0, 0.7, 1.1),
}
FIG24_SIGNS = {
    ("T2", "filter_gain"): 1, ("T2", "wc_gain"): 1, ("T2", "sc_gain"): 1,
    ("TSK (ocean)", "filter_gain"): -1,
    ("TSK (ocean)", "wc_gain"): -1,
    ("TSK (ocean)", "sc_gain"): 1,
}
CELL_A = (50, 50)
CELL_B = (50, 60)


def scale_at(t_idx: int) -> float:
    return 1.0 + 0.01 * t_idx


def score_at(var: str, g_idx: int, t_idx: int) -> float:
    return BASE_SCORES[var][g_idx] * scale_at(t_idx)


def create_synthetic_dataset(ocean_dir: Path, out_dir: Path) -> None:
    ocean_dir = Path(ocean_dir)
    out_dir = Path(out_dir)
    ocean_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    y_km, x_km = np.meshgrid(pm.MAP_CENTERS_KM, pm.MAP_CENTERS_KM, indexing="ij")
    radius = np.hypot(x_km, y_km)
    disk = radius <= 150.0
    base_maps = np.empty((2, 6, 101, 101), dtype=float)
    for v_idx, var in enumerate(pme.TABLE_VARIABLES):
        for g_idx in range(6):
            values = (
                BASE_SCORES[var][g_idx]
                + 0.02 * (g_idx + 1) * (1.0 - radius / 150.0)
                + 0.005 * (g_idx + 1) * np.cos(np.deg2rad(2.0 * x_km))
            )
            base_maps[v_idx, g_idx] = np.where(disk, values, np.nan)
    rings = np.arange(15, dtype=float)

    fig3_rows = []
    for t_idx, (t, time_str) in enumerate(zip(pm.EXPECTED_TIMES, pm.EXPECTED_TIME_STRS)):
        scale = scale_at(t_idx)
        ensmean_rmse = np.empty((2, 6), dtype=float)
        radial = np.empty((2, 6, 15), dtype=float)
        for v_idx, var in enumerate(pme.TABLE_VARIABLES):
            for g_idx, group in enumerate(pm.GROUP_SPECS):
                score = score_at(var, g_idx, t_idx)
                ensmean_rmse[v_idx, g_idx] = score
                radial[v_idx, g_idx] = (
                    BASE_SCORES[var][g_idx] + 0.03 * (g_idx + 1) * rings / 6.0
                ) * scale
                fig3_rows.append({
                    "time": time_str,
                    "hour_utc": float(pm.TIME_HOURS[t_idx]),
                    "variable": var,
                    "group": group["name"],
                    "coupling": group["coupling"],
                    "experiment": group["experiment"],
                    "filter": group["filter"],
                    "ensemble_mean_rmse_k": score,
                    "rms_spread_k": 0.2 * score + 0.1,
                    "crps_k": 0.1 * score + 0.05,
                    "is_prior": bool(pm.is_prior_hour(float(pm.TIME_HOURS[t_idx]))),
                })
        maps = base_maps * scale
        if t_idx in (0, 1, 2):
            maps[:, :, CELL_A[0], CELL_A[1]] = np.nan
        if t_idx in (0, 1):
            maps[:, :, CELL_B[0], CELL_B[1]] = np.nan
        metadata = {
            "cache_version": "mwr_ensmean_v1",
            "time": time_str,
            "variables": ["T2", "TSK"],
            "groups": [list(g) for g in pm.GROUP_SPECS],
        }
        np.savez(
            cache_dir / pm.cache_filename(t),
            time=np.array(time_str),
            ensmean_rmse=ensmean_rmse,
            radial=radial,
            maps=maps,
            metadata=np.array(json.dumps(metadata, sort_keys=True)),
        )
    pd.DataFrame(fig3_rows).to_csv(ocean_dir / "fig3_ensemble.csv", index=False)
    (ocean_dir / "fig3_ensemble.png").write_bytes(b"\x89PNG\r\n\x1a\nFIG3-EXACT-PNG")
    (ocean_dir / "fig3_ensemble.pdf").write_bytes(b"%PDF-1.4\nFIG3-EXACT-PDF\n")

    for var_label, file_var, excluded_0830, n_0830 in (
        ("T2", "T2", "033;048", 48),
        ("TSK (ocean)", "TSK", "033", 49),
    ):
        rows = []
        for t_idx, time_str in enumerate(pm.EXPECTED_TIME_STRS):
            for g_idx, group in enumerate(pm.GROUP_SPECS):
                excluded = excluded_0830 if time_str == "2018-09-10_08:30:00" else ""
                rows.append({
                    "time": time_str,
                    "experiment": group["experiment"],
                    "filter": group["filter"],
                    "center_lat": 14.0,
                    "center_lon": 147.8,
                    "center_pressure": 95000.0,
                    "n_members": n_0830 if excluded else 50,
                    "excluded_members": excluded,
                    "mean_points": 30325.0,
                    "rmse_k": OLD_SENTINEL + 0.01 * t_idx + 0.1 * g_idx
                              + (0.0 if var_label == "T2" else 10.0),
                    "source_cycle": ("10_00_00" if t_idx < 6
                                     else "10_03_00" if t_idx < 12 else "10_06_00"),
                    "baseline_rmse_k": OLD_SENTINEL,
                    "improvement_percent": 0.0,
                })
        pd.DataFrame(rows).to_csv(ocean_dir / pm.CSV_NAMES[file_var], index=False)


def compute_fig1(csv_lookup):
    old_vars = pm.VARIABLES
    pm.VARIABLES = pme.TABLE_VARIABLES
    try:
        return pm.compute_fig1_table(csv_lookup)
    finally:
        pm.VARIABLES = old_vars


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png_dpi(path: Path):
    data = Path(path).read_bytes()
    pos = 8
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        if ctype == b"pHYs":
            ppux, ppuy, unit = struct.unpack(">IIB", data[pos + 8:pos + 17])
            if unit == 1:
                return ppux * 0.0254, ppuy * 0.0254
            return None
        pos += 12 + length
    return None


class PlotEnsmeanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.ocean_dir = cls.root / "ocean"
        cls.out_dir = cls.root / "out"
        create_synthetic_dataset(cls.ocean_dir, cls.out_dir)
        cls.old = {
            var: pme.load_old_table(cls.ocean_dir / pm.CSV_NAMES[file_var])
            for var, file_var in zip(pme.TABLE_VARIABLES, pme.OLD_FILE_VARIABLES)
        }
        cls.fig3 = pme.load_fig3_ensemble(cls.ocean_dir / "fig3_ensemble.csv")
        cls.lookups = pme.fig3_lookups(cls.fig3)
        cls.cache = pme.load_ensmean_cache(cls.out_dir / "cache")
        cls.tables = {
            var: pme.build_timeseries_table(cls.old[var], cls.lookups[var], var)
            for var in pme.TABLE_VARIABLES
        }
        cls.csv_lookup = pme.csv_lookup_from_tables(cls.tables)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_constants_and_contract(self):
        self.assertEqual(pme.TABLE_VARIABLES, ("T2", "TSK (ocean)"))
        self.assertEqual(pme.DISPLAY_VARIABLES,
                         ("T2 (EnsMean)", "TSK (ocean, EnsMean)"))
        self.assertEqual(pme.METRIC_ID, "ensemble_mean_rmse_k")
        self.assertEqual(pme.ENSMEAN_TOL, 1e-7)
        self.assertEqual(pme.EXPECTED_SCORE_COUNT, 216)
        self.assertEqual(pme.BASELINE_GROUP, "NC-EAKF")
        self.assertEqual(pme.ENSMEAN_SHAPES, {
            "ensmean_rmse": (2, 6), "radial": (2, 6, 15),
            "maps": (2, 6, 101, 101),
        })
        self.assertEqual(pme.FIG3_FILES,
                         ("fig3_ensemble.png", "fig3_ensemble.pdf", "fig3_ensemble.csv"))
        self.assertEqual(len(pm.EXPECTED_TIME_STRS), 18)
        self.assertEqual(pm.cache_filename(pm.EXPECTED_TIMES[0]), "0030.npz")
        self.assertEqual(pm.cache_filename(pm.EXPECTED_TIMES[-1]), "0900.npz")

    def test_old_metadata_preserved_and_old_rmse_removed(self):
        metadata_cols = ("time", "experiment", "filter", "center_lat", "center_lon",
                         "center_pressure", "n_members", "excluded_members",
                         "mean_points", "source_cycle")
        for var in pme.TABLE_VARIABLES:
            old = self.old[var]
            new = self.tables[var]
            self.assertEqual(len(new), 108)
            self.assertEqual(list(new.columns), list(old.columns) + ["metric"])
            for col in metadata_cols:
                self.assertTrue(new[col].equals(old[col]), msg=f"{var} {col}")
            self.assertTrue((new["metric"] == pme.METRIC_ID).all())
            for col in ("rmse_k", "baseline_rmse_k", "improvement_percent"):
                values = new[col].to_numpy(dtype=float)
                self.assertFalse(np.any(np.isclose(values, OLD_SENTINEL)),
                                 msg=f"{var} {col} kept old member RMSE")

        t2_0830 = self.tables["T2"].loc[
            self.tables["T2"]["time"] == "2018-09-10_08:30:00"]
        tsk_0830 = self.tables["TSK (ocean)"].loc[
            self.tables["TSK (ocean)"]["time"] == "2018-09-10_08:30:00"]
        self.assertEqual(set(t2_0830["excluded_members"]), {"033;048"})
        self.assertEqual(set(tsk_0830["excluded_members"]), {"033"})
        self.assertEqual(set(t2_0830["n_members"]), {48})
        self.assertEqual(set(tsk_0830["n_members"]), {49})
        self.assertEqual(set(self.tables["T2"]["source_cycle"]),
                         {"10_00_00", "10_03_00", "10_06_00"})
        self.assertEqual(set(self.tables["TSK (ocean)"]["source_cycle"]),
                         {"10_00_00", "10_03_00", "10_06_00"})

    def test_old_table_validation_errors(self):
        bad_dir = self.root / "bad_old"
        bad_dir.mkdir(exist_ok=True)
        original = self.old["T2"]

        def check(frame, pattern, name):
            path = bad_dir / name
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, pattern):
                pme.load_old_table(path)

        check(pd.concat([original, original.iloc[[0]]], ignore_index=True),
              "expected 108 rows", "dup_rows.csv")
        check(original.drop(index=0), "expected 108 rows", "short.csv")
        frame = original.copy()
        frame.loc[0, "time"] = "2018-09-10_00:00:00"
        check(frame, "times do not match", "bad_time.csv")
        frame = original.copy()
        frame.loc[0, "filter"] = "UNKNOWN"
        check(frame, "groups do not match", "bad_group.csv")
        frame = original.copy()
        frame.loc[0, "rmse_k"] = np.nan
        check(frame, "non-finite rmse_k", "bad_rmse.csv")
        check(original.drop(columns=["rmse_k"]), "missing columns", "no_rmse.csv")
        with self.assertRaises(FileNotFoundError):
            pme.load_old_table(bad_dir / "absent.csv")


    def test_fig3_validation_and_join_alignment(self):
        self.assertEqual(len(self.fig3), 216)
        self.assertEqual(set(self.fig3["variable"]), set(pme.TABLE_VARIABLES))
        for var in pme.TABLE_VARIABLES:
            self.assertEqual(len(self.lookups[var]), 108)
            new = self.tables[var]
            for row in new.itertuples(index=False):
                key = (row.time, row.experiment, row.filter)
                self.assertAlmostEqual(float(row.rmse_k), self.lookups[var][key],
                                       places=12)

        bad_dir = self.root / "bad_fig3"
        bad_dir.mkdir(exist_ok=True)

        def check(frame, pattern, name):
            path = bad_dir / name
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, pattern):
                pme.load_fig3_ensemble(path)

        frame = self.fig3.copy()
        frame.loc[frame["variable"] == "TSK (ocean)", "variable"] = "TSK"
        check(frame, "variables", "bad_var.csv")
        check(self.fig3.drop(index=0), "expected 216 rows", "short.csv")
        frame = self.fig3.copy()
        frame.loc[0, "time"] = "2018-09-10_00:00:00"
        check(frame, "times do not match", "bad_time.csv")
        frame = self.fig3.copy()
        frame.loc[0, "group"] = "WC-EAKF"
        check(frame, "group names", "bad_group.csv")
        frame = self.fig3.copy()
        frame.loc[0, "experiment"] = "oceanAssim9Run9"
        check(frame, "groups do not match", "bad_exp.csv")
        frame = self.fig3.copy()
        frame.loc[0, "ensemble_mean_rmse_k"] = np.nan
        check(frame, "non-finite", "bad_score.csv")
        check(self.fig3.drop(columns=["ensemble_mean_rmse_k"]),
              "missing columns", "no_score.csv")

        lookup = dict(self.lookups["T2"])
        missing_key = next(iter(lookup))
        del lookup[missing_key]
        with self.assertRaisesRegex(ValueError, "join mismatch"):
            pme.build_timeseries_table(self.old["T2"], lookup, "T2")
        lookup = dict(self.lookups["T2"])
        lookup[("2018-09-10_00:30:00", "oceanAssim0Run0", "EXTRA")] = 1.0
        with self.assertRaisesRegex(ValueError, "join mismatch"):
            pme.build_timeseries_table(self.old["T2"], lookup, "T2")
        lookup = dict(self.lookups["T2"])
        lookup[missing_key] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pme.build_timeseries_table(self.old["T2"], lookup, "T2")


    def test_baseline_and_improvement_signs(self):
        for var in pme.TABLE_VARIABLES:
            new = self.tables[var]
            lookup = self.lookups[var]
            for time_str in pm.EXPECTED_TIME_STRS:
                base = lookup[(time_str, pme.BASELINE_EXPERIMENT, pme.BASELINE_FILTER)]
                sub = new[new["time"] == time_str]
                self.assertEqual(len(sub), 6)
                self.assertTrue(np.allclose(sub["baseline_rmse_k"].to_numpy(), base))
                scores = sub["rmse_k"].to_numpy(dtype=float)
                expected = 100.0 * (base - scores) / base
                self.assertTrue(np.allclose(sub["improvement_percent"].to_numpy(),
                                            expected, rtol=1e-12, atol=1e-12))
                base_row = sub[(sub["experiment"] == pme.BASELINE_EXPERIMENT)
                               & (sub["filter"] == pme.BASELINE_FILTER)]
                self.assertEqual(len(base_row), 1)
                self.assertEqual(float(base_row["improvement_percent"].iloc[0]), 0.0)
        t2_row = self.tables["T2"].iloc[1]
        self.assertEqual(t2_row["experiment"], "oceanAssim0Run0")
        self.assertEqual(t2_row["filter"], "QCF_RHF")
        self.assertAlmostEqual(float(t2_row["improvement_percent"]), 25.0, places=12)
        tsk_row = self.tables["TSK (ocean)"].iloc[1]
        self.assertAlmostEqual(float(tsk_row["improvement_percent"]), -20.0, places=12)

    def test_synthetic_cancellation_zero_score_not_member_rmse(self):
        lookup = dict(self.lookups["T2"])
        time0 = pm.EXPECTED_TIME_STRS[0]
        lookup[(time0, pme.BASELINE_EXPERIMENT, pme.BASELINE_FILTER)] = 2.0
        lookup[(time0, "oceanAssim0Run0", "QCF_RHF")] = 0.0
        table = pme.build_timeseries_table(self.old["T2"], lookup, "T2")
        sub = table[table["time"] == time0]
        target = sub[(sub["experiment"] == "oceanAssim0Run0")
                     & (sub["filter"] == "QCF_RHF")].iloc[0]
        self.assertEqual(float(target["rmse_k"]), 0.0)
        self.assertEqual(float(target["baseline_rmse_k"]), 2.0)
        self.assertEqual(float(target["improvement_percent"]), 100.0)
        base_row = sub[(sub["experiment"] == pme.BASELINE_EXPERIMENT)
                       & (sub["filter"] == pme.BASELINE_FILTER)].iloc[0]
        self.assertEqual(float(base_row["improvement_percent"]), 0.0)
        self.assertFalse(np.any(np.isclose(table["rmse_k"].to_numpy(dtype=float),
                                           OLD_SENTINEL)))

        lookup_both = {"T2": lookup, "TSK (ocean)": self.lookups["TSK (ocean)"]}
        fig1 = compute_fig1(lookup_both)
        row = fig1[(fig1["time"] == time0) & (fig1["variable"] == "T2")
                   & (fig1["contrast"] == "filter_gain")
                   & (fig1["series"] == "NC")].iloc[0]
        self.assertEqual(float(row["control_rmse_k"]), 2.0)
        self.assertEqual(float(row["target_rmse_k"]), 0.0)
        self.assertEqual(float(row["reduction_percent"]), 100.0)
        self.assertEqual(set(fig1["variable"]), set(pme.TABLE_VARIABLES))


    def test_cache_validation_errors(self):
        time_str = pm.EXPECTED_TIME_STRS[0]
        good = self.cache[time_str]
        base = {key: good[key] for key in pme.ENSMEAN_KEYS}
        path = self.root / "probe.npz"
        for key in pme.ENSMEAN_KEYS:
            bad = dict(base)
            del bad[key]
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, "missing arrays"):
                pme.load_ensmean_cache_file(path, time_str)
        for key in ("ensmean_rmse", "radial", "maps"):
            bad = dict(base)
            bad[key] = np.zeros((1, 1))
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, "shape"):
                pme.load_ensmean_cache_file(path, time_str)
        bad = dict(base)
        bad["time"] = np.array("2018-09-10_00:00:00")
        np.savez(path, **bad)
        with self.assertRaisesRegex(ValueError, "time"):
            pme.load_ensmean_cache_file(path, time_str)
        for key in ("ensmean_rmse", "radial"):
            bad = dict(base)
            bad[key] = good[key].copy()
            bad[key][0, 0] = np.nan
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                pme.load_ensmean_cache_file(path, time_str)
        with self.assertRaises(FileNotFoundError):
            pme.load_ensmean_cache_file(self.root / "absent.npz", time_str)

    def test_cross_check_all_216_and_tolerance(self):
        pme.cross_check_ensmean(self.csv_lookup, self.cache)
        time_str = pm.EXPECTED_TIME_STRS[0]

        def shifted(delta):
            bad_cache = dict(self.cache)
            entry = dict(bad_cache[time_str])
            arr = entry["ensmean_rmse"].copy()
            arr[0, 0] += delta
            entry["ensmean_rmse"] = arr
            bad_cache[time_str] = entry
            return bad_cache

        pme.cross_check_ensmean(self.csv_lookup, shifted(5e-8))
        with self.assertRaisesRegex(ValueError, "ensemble-mean RMSE mismatch"):
            pme.cross_check_ensmean(self.csv_lookup, shifted(2e-7))

        bad_lookup = {var: dict(self.csv_lookup[var]) for var in pme.TABLE_VARIABLES}
        key = (time_str, "oceanAssim0Run0", "EAKF")
        bad_lookup["T2"][key] = bad_lookup["T2"][key] + 1e-3
        with self.assertRaisesRegex(ValueError, "mismatch"):
            pme.cross_check_ensmean(bad_lookup, self.cache)
        bad_lookup = {var: dict(self.csv_lookup[var]) for var in pme.TABLE_VARIABLES}
        del bad_lookup["T2"][key]
        with self.assertRaisesRegex(ValueError, "missing CSV score"):
            pme.cross_check_ensmean(bad_lookup, self.cache)


    def test_fig1_uses_new_ensemble_mean_scores(self):
        fig1 = compute_fig1(self.csv_lookup)
        self.assertEqual(len(fig1), 18 * 2 * (3 + 2 + 2))
        self.assertEqual(set(fig1["variable"]), set(pme.TABLE_VARIABLES))
        group_by_name = {g["name"]: g for g in pm.GROUP_SPECS}
        for row in fig1.itertuples(index=False):
            cg = group_by_name[row.control_group]
            tg = group_by_name[row.target_group]
            lookup = self.csv_lookup[row.variable]
            control = lookup[(row.time, cg["experiment"], cg["filter"])]
            target = lookup[(row.time, tg["experiment"], tg["filter"])]
            self.assertAlmostEqual(row.control_rmse_k, control, places=12)
            self.assertAlmostEqual(row.target_rmse_k, target, places=12)
            self.assertAlmostEqual(row.reduction_percent,
                                   100.0 * (control - target) / control, places=10)
        sample = fig1[(fig1["time"] == pm.EXPECTED_TIME_STRS[0])
                      & (fig1["variable"] == "T2")
                      & (fig1["contrast"] == "filter_gain")
                      & (fig1["series"] == "NC")].iloc[0]
        self.assertEqual(float(sample["control_rmse_k"]), 2.0)
        self.assertEqual(float(sample["target_rmse_k"]), 1.5)
        self.assertEqual(float(sample["reduction_percent"]), 25.0)
        numeric = fig1[["control_rmse_k", "target_rmse_k",
                        "reduction_percent"]].to_numpy(dtype=float)
        self.assertFalse(np.any(np.isclose(numeric, OLD_SENTINEL)))

    def test_fig2_uses_new_radial_fields(self):
        old_vars = pm.VARIABLES
        pm.VARIABLES = pme.TABLE_VARIABLES
        try:
            values, fig2 = pm.compute_fig2(self.cache)
        finally:
            pm.VARIABLES = old_vars
        self.assertEqual(values.shape, (2, 3, 18, 15))
        self.assertEqual(len(fig2), 18 * 2 * 3 * 15)
        self.assertEqual(set(fig2["variable"]), set(pme.TABLE_VARIABLES))
        for (var, contrast), sign in FIG24_SIGNS.items():
            sub = fig2[(fig2["variable"] == var) & (fig2["contrast"] == contrast)]
            vals = sub["reduction_k"].to_numpy(dtype=float)
            self.assertTrue(np.isfinite(vals).all())
            if sign > 0:
                self.assertTrue((vals > 0).all(), msg=f"{var} {contrast}")
            else:
                self.assertTrue((vals < 0).all(), msg=f"{var} {contrast}")
        time0 = pm.EXPECTED_TIME_STRS[0]
        for c_idx, contrast in enumerate(pm.CONTRASTS):
            radial = self.cache[time0]["radial"][0]
            expected = float(np.mean([radial[c, 0] - radial[t, 0]
                                      for c, t in contrast["pairs"]]))
            self.assertAlmostEqual(values[0, c_idx, 0, 0], expected, places=12)
        numeric = fig2[["reduction_k"]].to_numpy(dtype=float)
        self.assertFalse(np.any(np.isclose(numeric, OLD_SENTINEL)))

    def test_fig4_uses_new_maps_and_16_of_18_support(self):
        old_vars = pm.VARIABLES
        pm.VARIABLES = pme.TABLE_VARIABLES
        try:
            reduction, counts = pm.compute_fig4(self.cache)
            table_dir = self.root / "fig4_tables"
            table_dir.mkdir(exist_ok=True)
            summary_path, npz_path = pm.write_fig4_tables(reduction, counts, table_dir)
        finally:
            pm.VARIABLES = old_vars
        self.assertEqual(reduction.shape, (2, 3, 101, 101))
        self.assertEqual(counts.shape, (2, 3, 101, 101))
        self.assertEqual(counts.dtype, np.int16)
        self.assertTrue((counts[:, :, CELL_A[0], CELL_A[1]] == 15).all())
        self.assertTrue(np.isnan(reduction[:, :, CELL_A[0], CELL_A[1]]).all())
        self.assertTrue((counts[:, :, CELL_B[0], CELL_B[1]] == 16).all())
        self.assertTrue(np.isfinite(reduction[:, :, CELL_B[0], CELL_B[1]]).all())
        self.assertTrue((counts[:, :, 0, 0] == 0).all())
        self.assertTrue(np.isnan(reduction[:, :, 0, 0]).all())
        self.assertEqual(int(counts.max()), 18)
        for (var, contrast), sign in FIG24_SIGNS.items():
            v_idx = pme.TABLE_VARIABLES.index(var)
            c_idx = [c["key"] for c in pm.CONTRASTS].index(contrast)
            panel = reduction[v_idx, c_idx]
            finite = panel[np.isfinite(panel)]
            self.assertGreater(finite.size, 0)
            if sign > 0:
                self.assertTrue((finite > 0).all(), msg=f"{var} {contrast}")
            else:
                self.assertTrue((finite < 0).all(), msg=f"{var} {contrast}")

        pairs = pm.CONTRASTS[0]["pairs"]
        iy, ix = CELL_B
        per_time = []
        for time_str in pm.EXPECTED_TIME_STRS[2:]:
            maps = self.cache[time_str]["maps"][0]
            per_time.append(np.mean([maps[c][iy, ix] - maps[t][iy, ix]
                                     for c, t in pairs]))
        self.assertAlmostEqual(reduction[0, 0, iy, ix], float(np.mean(per_time)),
                               places=12)

        summary = pd.read_csv(summary_path)
        self.assertEqual(set(summary["variable"]), set(pme.TABLE_VARIABLES))
        self.assertTrue((summary["min_valid_times_required"] == 16).all())
        self.assertTrue((summary["total_times"] == 18).all())
        with np.load(npz_path, allow_pickle=False) as npz:
            self.assertEqual(list(npz["variables"]), list(pme.TABLE_VARIABLES))
            self.assertEqual(int(npz["min_valid_times"]), 16)
            self.assertEqual(int(npz["total_times"]), 18)
            self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_A[0], CELL_A[1]]), 15)
            self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_B[0], CELL_B[1]]), 16)
        numeric = summary.select_dtypes(include="number").to_numpy(dtype=float)
        self.assertFalse(np.any(np.isclose(numeric, OLD_SENTINEL)))


    def test_end_to_end_cli_outputs_copies_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            root = Path(tmp_name)
            ocean = root / "ocean"
            out = root / "out"
            create_synthetic_dataset(ocean, out)
            protected = [p for p in list(ocean.rglob("*")) + list((out / "cache").rglob("*"))
                         if p.is_file()]
            before = {str(p): sha256(p) for p in protected}
            captured = []
            labels_seen = []
            orig_save = pm.save_figure
            orig_labels = pm.add_row_labels

            def spy_save(fig, out_dir_arg, stem):
                captured.append((stem, fig, Path(out_dir_arg)))
                return orig_save(fig, out_dir_arg, stem)

            def spy_labels(fig, axes, labels, *args, **kwargs):
                labels_seen.append(tuple(labels))
                return orig_labels(fig, axes, labels, *args, **kwargs)

            with mock.patch.object(pm, "save_figure", spy_save), \
                    mock.patch.object(pm, "add_row_labels", spy_labels), \
                    contextlib.redirect_stdout(io.StringIO()):
                pme.main(["--ocean-dir", str(ocean), "--out-dir", str(out)])

            after = {str(p): sha256(p) for p in protected}
            self.assertEqual(before, after)

            expected_stems = sorted([
                "fig1_contributions", "fig2_radius_time", "fig3_ensemble",
                "fig4_spatial", "t2_rmse_absolute", "t2_rmse_relative",
                "tsk_rmse_absolute", "tsk_rmse_relative",
            ])
            pngs = sorted(p.name for p in out.glob("*.png"))
            pdfs = sorted(p.name for p in out.glob("*.pdf"))
            csvs = sorted(p.name for p in out.glob("*.csv"))
            npzs = sorted(p.name for p in out.glob("*.npz"))
            self.assertEqual(pngs, [s + ".png" for s in expected_stems])
            self.assertEqual(pdfs, [s + ".pdf" for s in expected_stems])
            self.assertEqual(csvs, [
                "fig1_contributions.csv", "fig2_radius_time.csv",
                "fig3_ensemble.csv", "fig4_spatial_summary.csv",
                "t2_rmse_timeseries.csv", "tsk_rmse_timeseries.csv",
            ])
            self.assertEqual(npzs, ["fig4_spatial_composites.npz"])

            for name in pngs:
                if name.startswith("fig3_ensemble"):
                    continue
                path = out / name
                self.assertGreater(path.stat().st_size, 10000, msg=name)
                header = path.read_bytes()[:24]
                self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
                width, height = struct.unpack(">II", header[16:24])
                self.assertGreater(width, 1500, msg=name)
                self.assertGreater(height, 1000, msg=name)
                dpi = png_dpi(path)
                self.assertIsNotNone(dpi, msg=name)
                self.assertAlmostEqual(dpi[0], 300.0, delta=0.1, msg=name)
                self.assertAlmostEqual(dpi[1], 300.0, delta=0.1, msg=name)
            for name in pdfs:
                if name.startswith("fig3_ensemble"):
                    continue
                path = out / name
                self.assertGreater(path.stat().st_size, 5000, msg=name)
                self.assertEqual(path.read_bytes()[:4], b"%PDF")

            for name in pme.FIG3_FILES:
                self.assertEqual(sha256(ocean / name), sha256(out / name),
                                 msg=f"Fig3 copy changed: {name}")

            self.assertEqual(labels_seen, [tuple(pme.DISPLAY_VARIABLES)] * 3)
            fig_stems = sorted(stem for stem, _, _ in captured)
            self.assertEqual(fig_stems, sorted([
                "t2_rmse_absolute", "t2_rmse_relative",
                "tsk_rmse_absolute", "tsk_rmse_relative",
                "fig1_contributions", "fig2_radius_time", "fig4_spatial",
            ]))
            self.assertNotIn("fig3_ensemble", fig_stems)
            fig3_src = pd.read_csv(ocean / "fig3_ensemble.csv")
            new_tables = {}
            for var, fname, file_var in (
                ("T2", "t2_rmse_timeseries.csv", "T2"),
                ("TSK (ocean)", "tsk_rmse_timeseries.csv", "TSK"),
            ):
                new = pd.read_csv(out / fname, dtype={
                    "time": str, "experiment": str, "filter": str,
                    "excluded_members": str, "source_cycle": str,
                }, keep_default_na=False)
                old = pd.read_csv(ocean / pm.CSV_NAMES[file_var], dtype={
                    "time": str, "experiment": str, "filter": str,
                    "excluded_members": str, "source_cycle": str,
                }, keep_default_na=False)
                self.assertIn("12345.678", (ocean / pm.CSV_NAMES[file_var]).read_text())
                self.assertNotIn("12345.678", (out / fname).read_text())
                new_tables[var] = new
                self.assertEqual(len(new), 108)
                self.assertEqual(list(new.columns), list(old.columns) + ["metric"])
                self.assertTrue((new["metric"] == pme.METRIC_ID).all())
                for col in ("time", "experiment", "filter", "excluded_members",
                            "source_cycle"):
                    self.assertEqual(list(new[col]), list(old[col]), msg=f"{var} {col}")
                for col in ("center_lat", "center_lon", "center_pressure",
                            "n_members", "mean_points"):
                    self.assertTrue(np.allclose(new[col].to_numpy(dtype=float),
                                                old[col].to_numpy(dtype=float)))
                self.assertEqual(list(new.loc[new["time"] == "2018-09-10_08:30:00",
                                               "excluded_members"]),
                                 ["033;048"] * 6 if var == "T2" else ["033"] * 6)
                lookup = {
                    (row.time, row.experiment, row.filter):
                        float(row.ensemble_mean_rmse_k)
                    for row in fig3_src[fig3_src["variable"] == var].itertuples(index=False)
                }
                self.assertEqual(len(lookup), 108)
                for time_str in pm.EXPECTED_TIME_STRS:
                    base = lookup[(time_str, pme.BASELINE_EXPERIMENT, pme.BASELINE_FILTER)]
                    sub = new[new["time"] == time_str]
                    self.assertTrue(np.allclose(sub["baseline_rmse_k"].to_numpy(), base))
                    for row in sub.itertuples(index=False):
                        score = lookup[(row.time, row.experiment, row.filter)]
                        self.assertAlmostEqual(float(row.rmse_k), score, places=12)
                        self.assertAlmostEqual(
                            float(row.improvement_percent),
                            100.0 * (base - score) / base, places=10)

            fig1_out = pd.read_csv(out / "fig1_contributions.csv")
            fig2_out = pd.read_csv(out / "fig2_radius_time.csv")
            fig4_summary = pd.read_csv(out / "fig4_spatial_summary.csv")
            self.assertEqual(set(fig1_out["variable"]), set(pme.TABLE_VARIABLES))
            self.assertEqual(set(fig2_out["variable"]), set(pme.TABLE_VARIABLES))
            self.assertEqual(list(fig4_summary["variable"]),
                             [pme.TABLE_VARIABLES[0]] * 3 + [pme.TABLE_VARIABLES[1]] * 3)
            self.assertEqual(len(fig1_out), 252)
            self.assertEqual(len(fig2_out), 1620)
            self.assertTrue((fig4_summary["min_valid_times_required"] == 16).all())
            self.assertTrue((fig4_summary["total_times"] == 18).all())
            for frame in (fig1_out, fig2_out, fig4_summary):
                numeric = frame.select_dtypes(include="number").to_numpy(dtype=float)
                self.assertFalse(np.any(np.isclose(numeric, OLD_SENTINEL)))
            with np.load(out / "fig4_spatial_composites.npz", allow_pickle=False) as npz:
                self.assertEqual(list(npz["variables"]), list(pme.TABLE_VARIABLES))
                self.assertEqual(int(npz["min_valid_times"]), 16)
                self.assertEqual(int(npz["total_times"]), 18)
                self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_A[0], CELL_A[1]]), 15)
                self.assertEqual(int(npz["n_valid_times"][0, 0, CELL_B[0], CELL_B[1]]), 16)
                self.assertTrue(np.isnan(npz["mse_reduction_k2"][:, :, CELL_A[0], CELL_A[1]]).all())
                self.assertTrue(np.isfinite(npz["mse_reduction_k2"][:, :, CELL_B[0], CELL_B[1]]).all())
            self.assertEqual((ocean / "fig3_ensemble.csv").read_bytes(),
                             (out / "fig3_ensemble.csv").read_bytes())
            fig_by_stem = {stem: fig for stem, fig, _ in captured}
            group_names = [g["name"] for g in pm.GROUP_SPECS]
            for prefix, var in (("t2", "T2"), ("tsk", "TSK (ocean)")):
                table = new_tables[var]
                for suffix, col, percent in (
                    ("absolute", "rmse_k", False),
                    ("relative", "improvement_percent", True),
                ):
                    stem = f"{prefix}_rmse_{suffix}"
                    fig = fig_by_stem[stem]
                    self.assertEqual(len(fig.axes), 1, msg=stem)
                    ax = fig.axes[0]
                    lines = [ln for ln in ax.lines if ln.get_label() in group_names]
                    self.assertEqual([ln.get_label() for ln in lines], group_names)
                    for g_idx, line in enumerate(lines):
                        self.assertEqual(line.get_color(), pm.GROUP_COLORS[g_idx])
                        self.assertEqual(line.get_marker(), pm.GROUP_MARKERS[g_idx])
                        if pm.GROUP_LINESTYLES[g_idx] == "-":
                            self.assertEqual(line.get_linestyle(), "-")
                        else:
                            self.assertNotEqual(line.get_linestyle(), "-")
                    leg = ax.get_legend()
                    self.assertIsNotNone(leg)
                    self.assertEqual([t.get_text() for t in leg.get_texts()], group_names)
                    anchor = leg.get_bbox_to_anchor()
                    self.assertIsNotNone(anchor)
                    self.assertGreater(anchor.transformed(ax.transAxes).x0, 1.0)
                    self.assertEqual([t.get_text() for t in ax.get_xticklabels()],
                                     [f"{h:02d}" for h in range(1, 10)])
                    self.assertIn("UTC", ax.get_xlabel())
                    self.assertIn("10 September 2018", ax.get_xlabel())
                    ylabel = ax.get_ylabel()
                    self.assertIn("ensemble-mean RMSE", ylabel)
                    if percent:
                        self.assertIn("reduction", ylabel)
                        self.assertIn("NC-EAKF", ylabel)
                        self.assertIn("(%)", ylabel)
                        self.assertTrue(any(
                            len(ln.get_xdata()) == 2
                            and np.allclose(ln.get_ydata(), 0.0) for ln in ax.lines))
                    else:
                        self.assertIn("(K)", ylabel)
                    for g_idx, line in enumerate(lines):
                        group = pm.GROUP_SPECS[g_idx]
                        sub = table[
                            (table["experiment"] == group["experiment"])
                            & (table["filter"] == group["filter"])].copy()
                        sub["hour_utc"] = sub["time"].map(pme.HOUR_BY_TIME)
                        sub = sub.sort_values("hour_utc")
                        self.assertTrue(np.allclose(
                            line.get_xdata(), sub["hour_utc"].to_numpy(dtype=float)))
                        self.assertTrue(np.allclose(
                            line.get_ydata(), sub[col].to_numpy(dtype=float)))
            for stem, n_axes in (("fig1_contributions", 6),
                                 ("fig2_radius_time", 12),
                                 ("fig4_spatial", 12)):
                fig = fig_by_stem[stem]
                self.assertEqual(len(fig.axes), n_axes, msg=stem)
                texts = {t.get_text() for t in fig.texts}
                for label in pme.DISPLAY_VARIABLES:
                    self.assertIn(label, texts, msg=stem)

            with self.assertRaisesRegex(ValueError, "separate"):
                pme.run(ocean, ocean)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                pme.main(["--ocean-dir", str(ocean), "--out-dir", str(ocean)])
            with contextlib.redirect_stdout(io.StringIO()):
                pme.main(["--ocean-dir", str(ocean), "--out-dir", str(out)])
            self.assertEqual(sorted(p.name for p in out.glob("*.png")),
                             [s + ".png" for s in expected_stems])
            for name in pme.FIG3_FILES:
                self.assertEqual(sha256(ocean / name), sha256(out / name))
            self.assertEqual(before, {str(p): sha256(p)
                                      for p in protected if Path(p).is_file()})


if __name__ == "__main__":
    unittest.main()
