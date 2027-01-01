"""Synthetic tests for audit_initial_fields."""
from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pandas as pd

import audit_initial_fields as audit

BASES = {"T2": 290.0, "TSK": 290.0, "PBLH": 500.0, "OM_ML": 20.0, "LANDMASK": 0.0,
         "T": 285.0, "THM": 300.0, "P": 95000.0, "QVAPOR": 0.01, "OM_TMP": 10.0}
STAGE_OFFSET = {"A": 0.0, "Z": 1.0, "F": 2.0, "B": 3.0}
COUPLING_OFFSET = {"SC": 0.5, "WC": 0.0}


def write_wrf_file(path, valid_time, use_theta=0):
    """Write a tiny 2-level synthetic WRF-like file (21x21 grid, sampled to 2x2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(str(path), "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("DateStrLen", len(valid_time))
        ds.createDimension("bottom_top", 2)
        ds.createDimension("s_rho", 2)
        ds.createDimension("south_north", 21)
        ds.createDimension("west_east", 21)
        if use_theta is not None:
            ds.setncattr("USE_THETA_M", use_theta)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        times[0, :] = np.array(list(valid_time), dtype="S1")
        for name in audit.FIELDS_2D:
            v = ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))
            v[0] = 0.0 if name == "LANDMASK" else 100.0
        for name in audit.FIELDS_3D:
            vdim = "s_rho" if name == "OM_TMP" else "bottom_top"
            v = ds.createVariable(name, "f4", ("Time", vdim, "south_north", "west_east"))
            v[0, 0] = 10.0  # index 0: lowest atmosphere / shallowest ocean level
            v[0, 1] = 99.0  # other level: must not be selected


def make_stage_data(stage, coupling, land=False):
    """Deterministic fake stage data keyed by stage and coupling."""
    data = {}
    for i, name in enumerate(audit.FIELDS):
        data[name] = np.full((2, 2), BASES[name] + 0.1 * i
                             + STAGE_OFFSET[stage] + COUPLING_OFFSET[coupling])
    if stage == "F":
        data["THM"] = data["THM"] + 0.25
    data["LANDMASK"] = np.ones((2, 2)) if land else np.zeros((2, 2))
    return data


def fake_load(calls, land=False):
    def _load(path, valid_time):
        path = Path(path)
        calls.append((path, valid_time))
        text = str(path)
        coupling = "SC" if "oceanAssim1Run1" in text else "WC"
        if "analysis" in text:
            stage = "A"
        elif valid_time[14:16] == "30":
            stage = "F"
        elif re.search(r"/wrfout/10_(\d{2})_00/", text).group(1) == valid_time[11:13]:
            stage = "Z"
        else:
            stage = "B"
        return make_stage_data(stage, coupling, land=land)
    return _load


class LoadStageTests(unittest.TestCase):
    def test_index0_and_metadata(self):
        vt = "2018-09-10_00:00:00"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / f"wrfout_d02_{vt}"
            write_wrf_file(path, vt)
            data = audit.load_stage(path, vt)
            for name in audit.FIELDS:
                self.assertEqual(data[name].shape, (2, 2), name)
            for name in audit.FIELDS_3D:  # index 0 (10.0), not -1 (99.0)
                np.testing.assert_allclose(data[name], 10.0, err_msg=name)
            for name in ("T2", "TSK", "PBLH", "OM_ML"):
                np.testing.assert_allclose(data[name], 100.0, err_msg=name)
            np.testing.assert_allclose(data["LANDMASK"], 0.0)
            with self.assertRaises(ValueError):  # Times mismatch
                audit.load_stage(path, "2018-09-10_03:00:00")
            bad = Path(td) / "bad_theta.nc"
            write_wrf_file(bad, vt, use_theta=1)
            with self.assertRaises(ValueError):
                audit.load_stage(bad, vt)
            missing = Path(td) / "missing_theta.nc"
            write_wrf_file(missing, vt, use_theta=None)
            with self.assertRaises(ValueError):
                audit.load_stage(missing, vt)


class RunAuditTests(unittest.TestCase):
    def test_stages_paths_within_scwc_and_cycle_grouping(self):
        with tempfile.TemporaryDirectory() as td:
            root, out = Path(td) / "root", Path(td) / "out"
            calls = []
            with mock.patch.object(audit, "load_stage", side_effect=fake_load(calls)):
                audit.run_audit(root, out, ["001"], [0, 3])

            sc_eakf = root / "oceanAssim1Run1" / "EAKF"
            z0 = (sc_eakf / "wrfout" / "10_00_00" / "001" / "wrfout_d02_2018-09-10_00:00:00",
                  "2018-09-10_00:00:00")
            f0 = (sc_eakf / "wrfout" / "10_00_00" / "001" / "wrfout_d02_2018-09-10_00:30:00",
                  "2018-09-10_00:30:00")
            z3 = (sc_eakf / "wrfout" / "10_03_00" / "001" / "wrfout_d02_2018-09-10_03:00:00",
                  "2018-09-10_03:00:00")
            f3 = (sc_eakf / "wrfout" / "10_03_00" / "001" / "wrfout_d02_2018-09-10_03:30:00",
                  "2018-09-10_03:30:00")
            b3 = (sc_eakf / "wrfout" / "10_00_00" / "001" / "wrfout_d02_2018-09-10_03:00:00",
                  "2018-09-10_03:00:00")
            for expected in (z0, f0, z3, f3, b3):
                self.assertIn(expected, calls)
            self.assertEqual(f0[0].parent, z0[0].parent)  # F shares Z tag dir
            self.assertEqual(f3[0].parent, z3[0].parent)
            # 2 filters x 2 couplings x (cycle 0: A,Z,F; cycle 3: A,Z,F,B)
            self.assertEqual(len(calls), 2 * 2 * (3 + 4))

            long_df = pd.read_csv(out / audit.LONG_CSV)
            summary_df = pd.read_csv(out / audit.SUMMARY_CSV)

            within_pairs = {"T-THM": ("T", "THM"), "TSK-OM_TMP": ("TSK", "OM_TMP")}
            for stage in ("A", "Z", "F", "B"):
                cycles_seen = [0, 3] if stage != "B" else [3]
                for field, (left, right) in within_pairs.items():
                    sub = long_df[(long_df["comparison"] == "within")
                                  & (long_df["stage"] == stage)
                                  & (long_df["field"] == field)]
                    self.assertEqual(len(sub), 2 * 2 * len(cycles_seen), (stage, field))
                    self.assertEqual(sorted(sub["cycle"].unique()), cycles_seen)
                    for _, row in sub.iterrows():
                        data = make_stage_data(stage, row["coupling"])
                        self.assertEqual(int(row["point_count"]), 4)
                        self.assertAlmostEqual(
                            row["mean_diff"], float(np.mean(data[left] - data[right])),
                            places=10, msg=(stage, field, row["coupling"]))

            scwc = long_df[long_df["comparison"] == "SC-WC"]
            self.assertEqual(set(scwc["stage"]), {"A", "Z", "F"})
            for stage in ("A", "Z", "F"):
                sub = scwc[scwc["stage"] == stage]
                self.assertEqual(len(sub), 2 * 2 * len(audit.FIELDS))
                sc, wc = make_stage_data(stage, "SC"), make_stage_data(stage, "WC")
                for _, row in sub.iterrows():
                    self.assertAlmostEqual(
                        row["mean_diff"],
                        float(np.mean(sc[row["field"]] - wc[row["field"]])), places=10)

            key_cols = ["filter", "coupling", "cycle", "comparison", "stage", "field"]
            self.assertIn("cycle", summary_df.columns)
            self.assertFalse(summary_df.duplicated(subset=key_cols).any())
            for cycle in (0, 3):  # cycles 00 and 03 must stay separate
                for stage in ("A", "F"):
                    row = summary_df[(summary_df["filter"] == "EAKF")
                                     & (summary_df["coupling"] == "SC")
                                     & (summary_df["cycle"] == cycle)
                                     & (summary_df["comparison"] == "within")
                                     & (summary_df["stage"] == stage)
                                     & (summary_df["field"] == "T-THM")]
                    self.assertEqual(len(row), 1, (cycle, stage))
                    self.assertEqual(int(row["point_count"].iloc[0]), 4)
                    if stage == "F":
                        self.assertAlmostEqual(float(row["mean_diff"].iloc[0]), -15.35, places=10)
            b_summary = summary_df[(summary_df["comparison"] == "within")
                                   & (summary_df["stage"] == "B")]
            self.assertEqual(set(b_summary["cycle"]), {3})

    def test_raises_when_no_valid_sampled_points(self):
        with self.assertRaises(ValueError):
            audit.summarize_diff(np.array([]))
        with tempfile.TemporaryDirectory() as td:
            calls = []
            with mock.patch.object(audit, "load_stage", side_effect=fake_load(calls, land=True)):
                with self.assertRaises(ValueError):
                    audit.run_audit(Path(td) / "root", Path(td) / "out", ["001"], [0])


if __name__ == "__main__":
    unittest.main()
