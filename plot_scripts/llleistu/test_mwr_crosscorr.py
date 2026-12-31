#!/usr/bin/env python3
"""Synthetic tests for mwr_crosscorr (Fig. 5 SST-prior vs Hx cross-correlation)."""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import mwr_crosscorr as mcc
import plot_rmse

LATS = np.arange(13.5, 14.51, 0.25)
LONS = np.arange(145.5, 146.51, 0.25)
LAT2D, LON2D = np.meshgrid(LATS, LONS, indexing="ij")
SITES = [
    # raw_id, lat, lon, kept, dart_qc
    (1, 14.00, 146.00, 1, 2),
    (2, 14.10, 146.10, 1, 7),
    (3, 13.90, 145.90, 0, None),
    (5, 14.20, 145.80, 1, 2),
]
EXCLUDED_RAW_ID = 4
ALL_AUDIT_RAW_IDS = [1, 2, 3, 4, 5]


def _seed(cycle_hour: int, filt: str) -> float:
    if cycle_hour == 0:
        return 0.3
    return 1.2 + 0.37 * cycle_hour + (0.8 if filt == "QCF_RHF" else 0.0)


def _member_params(cycle_hour: int, filt: str):
    seed = _seed(cycle_hour, filt)
    m = np.arange(1, mcc.N_MEMBERS + 1, dtype=float)
    a = 0.45 * np.sin(0.21 * m + seed) + 0.04 * (m - 25.5) / 25.0
    b = 0.30 * np.cos(0.17 * m + 0.5 * seed)
    c = 0.25 * np.sin(0.11 * m + 0.7 * seed)
    return a, b, c


def _hx_vector(cycle_hour: int, filt: str, raw_id: int, m: int) -> float:
    a, _, _ = _member_params(cycle_hour, filt)
    seed = _seed(cycle_hour, filt)
    return float(
        250.0 + 0.65 * a[m - 1]
        + 0.30 * np.cos(0.29 * m + 0.13 * raw_id + seed)
        + 0.02 * raw_id
    )


def _analytic_sst(cycle_hour: int, filt: str, lat: float, lon: float) -> np.ndarray:
    a, b, c = _member_params(cycle_hour, filt)
    return 290.0 + a + b * (lat - 14.0) + c * (lon - 146.0)


def write_prior_nc(path: Path, cycle_hour: int, filt: str, member: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a, b, c = _member_params(cycle_hour, filt)
    field0 = 290.0 + a[member - 1] + b[member - 1] * (LAT2D - 14.0) \
        + c[member - 1] * (LON2D - 146.0)
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", 1)
        nc.createDimension("ocean_layer_stag", 2)
        nc.createDimension("south_north", LAT2D.shape[0])
        nc.createDimension("west_east", LAT2D.shape[1])
        nc.createVariable("XLAT", "f8", ("Time", "south_north", "west_east"))[0] = LAT2D
        nc.createVariable("XLONG", "f8", ("Time", "south_north", "west_east"))[0] = LON2D
        nc.createVariable("LANDMASK", "f8", ("Time", "south_north", "west_east"))[0] = 0.0
        om = nc.createVariable(
            "OM_TMP", "f8", ("Time", "ocean_layer_stag", "south_north", "west_east"))
        om[0, 0, :, :] = field0
        om[0, 1, :, :] = 280.0


def write_hx_file(path: Path, cycle_hour: int, filt: str, member: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.empty(mcc.NOBS_RAW, dtype=float)
    site_map = {raw_id: (lat, lon) for raw_id, lat, lon, _, _ in SITES}
    for pos in range(mcc.NOBS_RAW):
        raw_id = pos + 1
        if raw_id in site_map:
            values[pos] = _hx_vector(cycle_hour, filt, raw_id, member)
        else:
            values[pos] = 250.0 + 0.001 * raw_id + 0.1 * np.sin(0.1 * member + raw_id)
    np.savetxt(path, values.reshape(-1, 1), fmt="%.12f")


def write_nr_file(path: Path, center_idx: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    psfc = np.full(LAT2D.shape, 101000.0)
    psfc[center_idx] = 97000.0
    with Dataset(path, "w") as nc:
        nc.createDimension("Time", 1)
        nc.createDimension("south_north", LAT2D.shape[0])
        nc.createDimension("west_east", LAT2D.shape[1])
        nc.createVariable("XLAT", "f8", ("Time", "south_north", "west_east"))[0] = LAT2D
        nc.createVariable("XLONG", "f8", ("Time", "south_north", "west_east"))[0] = LON2D
        nc.createVariable("PSFC", "f8", ("Time", "south_north", "west_east"))[0] = psfc


def _fmt(value) -> str:
    return "" if value is None else format(float(value), ".12g")


def write_audit_csv(path: Path, cycle_hour: int, filt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    site_by_raw = {raw_id: (lat, lon) for raw_id, lat, lon, _, _ in SITES}
    rows = []
    base_id = 0
    final_id = 0
    for raw_id in ALL_AUDIT_RAW_IDS:
        lat = float(LAT2D.flat[raw_id % LAT2D.size])
        lon = float(LON2D.flat[raw_id % LON2D.size])
        if raw_id in site_by_raw:
            lat, lon = site_by_raw[raw_id]
        if raw_id == EXCLUDED_RAW_ID:
            rows.append({
                "raw_obs_id_1based": raw_id,
                "base_filtered_id_1based": "",
                "final_filtered_id_1based": "",
                "latitude": _fmt(lat),
                "longitude": _fmt(lon),
                "original_mask": 0,
                "status": "excluded_by_original_mask",
                "sst_background_mean": "",
                "sst_nr": "",
                "sst_error_nr_minus_background": "",
                "hx_mean": "",
                "actual_observation": "",
                "innovation": "",
                "cov_sst_hx": "",
                "direction_score": "",
                "keep_final": 0,
            })
            continue
        base_id += 1
        _, lat, lon, kept, _ = next(s for s in SITES if s[0] == raw_id)
        x = _analytic_sst(cycle_hour, filt, lat, lon)
        hx = np.asarray(
            [_hx_vector(cycle_hour, filt, raw_id, m)
             for m in range(1, mcc.N_MEMBERS + 1)], dtype=float)
        moments = mcc.paired_moments(x, hx)
        actual_obs = 250.0 + 0.02 * raw_id + 0.01 * _seed(cycle_hour, filt)
        innovation = actual_obs - moments.mean_y
        sst_nr = moments.mean_x + 0.15 + 0.01 * raw_id
        sst_error = sst_nr - moments.mean_x
        score = moments.cov * innovation * sst_error
        if kept:
            final_id += 1
            final_id_text = final_id
            status = "kept_nonreverse"
        else:
            final_id_text = ""
            status = "rejected_reverse"
        rows.append({
            "raw_obs_id_1based": raw_id,
            "base_filtered_id_1based": base_id,
            "final_filtered_id_1based": final_id_text,
            "latitude": _fmt(lat),
            "longitude": _fmt(lon),
            "original_mask": 1,
            "status": status,
            "sst_background_mean": _fmt(moments.mean_x),
            "sst_nr": _fmt(sst_nr),
            "sst_error_nr_minus_background": _fmt(sst_error),
            "hx_mean": _fmt(moments.mean_y),
            "actual_observation": _fmt(actual_obs),
            "innovation": _fmt(innovation),
            "cov_sst_hx": _fmt(moments.cov),
            "direction_score": _fmt(score),
            "keep_final": kept,
        })
    pd.DataFrame.from_records(rows, columns=list(mcc.AUDIT_COLUMNS)).to_csv(path, index=False)


def write_dart_final(path: Path, cycle_hour: int, filt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = [(raw_id, qc) for raw_id, lat, lon, kept, qc in SITES if kept]
    lines: list[str] = [" obs_sequence", " num_obs", "          3"]
    for final_id, (raw_id, qc) in enumerate(kept, start=1):
        actual_obs = 250.0 + 0.02 * raw_id + 0.01 * _seed(cycle_hour, filt)
        lines.append(f" OBS        {final_id}")
        for _ in range(11):
            lines.append(f"   {actual_obs:.12f}")
        lines.append("   0")
        lines.append(f"   {qc}")
    path.write_text("\n".join(lines) + "\n")


def build_fixture(root: Path) -> None:
    for cycle_hour in mcc.CYCLES:
        tag = mcc.cycle_tag(cycle_hour)
        t = mcc.cycle_datetime(cycle_hour)
        write_nr_file(plot_rmse.nr_file(root, t), (2, 2))
        for filt in mcc.FILTERS:
            audit = mcc.audit_path(root, filt, cycle_hour)
            write_audit_csv(audit, cycle_hour, filt)
            for member in mcc.MEMBERS:
                write_hx_file(mcc.hx_member_path(root, filt, cycle_hour, member),
                              cycle_hour, filt, int(member))
                write_prior_nc(mcc.prior_member_path(root, filt, cycle_hour, member),
                               cycle_hour, filt, int(member))
            write_dart_final(mcc.dart_final_path(root, filt, cycle_hour),
                             cycle_hour, filt)
            # cycle-0 ocean obs_seq.out files are byte-identical across filters
            out_path = mcc.dart_obs_seq_out_path(root, filt, cycle_hour)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"obs_sequence\nsynthetic LACC obs_seq.out\n")


class PairedMomentsTest(unittest.TestCase):
    def test_matches_numpy(self):
        rng = np.random.default_rng(7)
        x = rng.normal(290.0, 0.5, 50)
        y = rng.normal(250.0, 0.8, 50)
        got = mcc.paired_moments(x, y)
        self.assertAlmostEqual(got.mean_x, float(np.mean(x)), places=12)
        self.assertAlmostEqual(got.mean_y, float(np.mean(y)), places=12)
        self.assertAlmostEqual(got.cov, float(np.cov(x, y, ddof=1)[0, 1]), places=12)
        self.assertAlmostEqual(got.corr, float(np.corrcoef(x, y)[0, 1]), places=12)
        self.assertAlmostEqual(got.std_x, float(np.std(x, ddof=1)), places=12)
        self.assertAlmostEqual(got.std_y, float(np.std(y, ddof=1)), places=12)

    def test_constant_members_give_zero_cov_and_nan_corr(self):
        x = np.full(50, 250.0001)
        y = np.linspace(1.0, 2.0, 50)
        got = mcc.paired_moments(x, y)
        self.assertEqual(got.mean_x, 250.0001)
        self.assertEqual(got.cov, 0.0)
        self.assertEqual(got.std_x, 0.0)
        self.assertTrue(np.isnan(got.corr))

    def test_ddof1_not_ddof0(self):
        x = np.arange(50, dtype=float)
        y = x * 2.0 + 1.0
        got = mcc.paired_moments(x, y)
        self.assertAlmostEqual(got.cov, float(np.cov(x, y, ddof=1)[0, 1]), places=12)
        self.assertAlmostEqual(got.cov, 2.0 * np.sum((x - x.mean()) ** 2) / 49.0, places=10)
        self.assertAlmostEqual(got.corr, 1.0, places=12)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(mcc.CrossCorrError):
            mcc.paired_moments(np.ones(50), np.ones(49))


class PriorSamplingTest(unittest.TestCase):
    def test_vectorised_affine_sampling_exact(self):
        stack = np.empty((mcc.N_MEMBERS,) + LAT2D.shape, dtype=float)
        for m in range(mcc.N_MEMBERS):
            stack[m] = 290.0 + 0.1 * m + (0.2 + 0.01 * m) * (LAT2D - 14.0) \
                + (0.3 - 0.005 * m) * (LON2D - 146.0)
        land = np.zeros(LAT2D.shape, dtype=float)
        site_lats = np.array([14.0, 14.1, 13.9])
        site_lons = np.array([146.0, 146.1, 145.9])
        got = mcc.sample_prior_at_sites(
            LAT2D, LON2D, land, stack, site_lats, site_lons, np.array([1, 2, 3]))
        self.assertEqual(got.shape, (3, mcc.N_MEMBERS))
        for si, (lat, lon) in enumerate(zip(site_lats, site_lons)):
            expected = 290.0 + 0.1 * np.arange(mcc.N_MEMBERS) \
                + (0.2 + 0.01 * np.arange(mcc.N_MEMBERS)) * (lat - 14.0) \
                + (0.3 - 0.005 * np.arange(mcc.N_MEMBERS)) * (lon - 146.0)
            np.testing.assert_allclose(got[si], expected, rtol=0, atol=1e-10)

    def test_non_water_nearest_point_refused(self):
        stack = np.zeros((mcc.N_MEMBERS,) + LAT2D.shape, dtype=float)
        land = np.zeros(LAT2D.shape, dtype=float)
        land[2, 2] = 1.0  # site (14.0, 146.0)
        with self.assertRaises(mcc.CrossCorrError):
            mcc.sample_prior_at_sites(
                LAT2D, LON2D, land, stack, np.array([14.0]), np.array([146.0]))

    def test_geometry_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for member in mcc.MEMBERS:
                write_prior_nc(
                    mcc.prior_member_path(root, "EAKF", 0, member), 0, "EAKF", int(member))
            # Corrupt member 002 grid: shape/coordinate mismatch must refuse.
            bad = mcc.prior_member_path(root, "EAKF", 0, "002")
            with Dataset(bad, "a") as nc:
                nc.variables["XLAT"][0, 0, 0] += 0.5
            with self.assertRaises(mcc.CrossCorrError):
                mcc.load_prior_stack(root, "EAKF", 0)


class DartParserTest(unittest.TestCase):
    def test_parse_and_link_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "obs_seq.final"
            lines = []
            for obs_num, y, qc in ((1, 250.5, 2), (2, 251.5, 7)):
                lines.append(f" OBS        {obs_num}")
                for _ in range(11):
                    lines.append(f"   {y:.10f}")
                lines.append("   -1")
                lines.append(f"   {qc}")
            path.write_text("\n".join(lines) + "\n")
            blocks = mcc.parse_obs_seq_final(path)
            self.assertEqual([b.obs_num for b in blocks], [1, 2])
            self.assertEqual([b.y for b in blocks], [250.5, 251.5])
            self.assertEqual([b.qc for b in blocks], [2, 7])
            self.assertEqual([b.qc_first for b in blocks], [-1, -1])

    def test_unexpected_qc_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "obs_seq.final"
            body = [" OBS        1"] + ["   250.0"] * 11 + ["   0", "   3"]
            path.write_text("\n".join(body) + "\n")
            with self.assertRaises(mcc.CrossCorrError):
                mcc.parse_obs_seq_final(path)

    def test_y_mismatch_and_count_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = mcc.audit_path(root, "EAKF", 0)
            write_audit_csv(audit, 0, "EAKF")
            audit_rows = mcc.load_audit(audit)
            kept = [r for r in audit_rows if r.original_mask == 1 and r.keep_final == 1]
            self.assertEqual(len(kept), 3)
            blocks = [mcc.DartBlock(i + 1, r.actual_observation, -1, 2)
                      for i, r in enumerate(kept)]
            # valid mapping
            mapping = mcc.apply_dart_qc(audit_rows, blocks, Path("x"))
            self.assertTrue(all(v[1] == 1 for v in mapping.values()))
            # y mismatch
            bad = [mcc.DartBlock(1, kept[0].actual_observation + 0.01, -1, 2),
                   blocks[1], blocks[2]]
            with self.assertRaises(mcc.CrossCorrError):
                mcc.apply_dart_qc(audit_rows, bad, Path("x"))
            # count mismatch
            with self.assertRaises(mcc.CrossCorrError):
                mcc.apply_dart_qc(audit_rows, blocks[:2], Path("x"))


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "root"
        cls.out = Path(cls.tmp.name) / "out"
        build_fixture(cls.root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cls.result = mcc.run(cls.root, cls.out)
        cls.stdout = buf.getvalue()
        cls.sites = pd.read_csv(cls.out / "fig5_sites.csv")
        cls.summary = pd.read_csv(cls.out / "fig5_qc_summary.csv")
        cls.npz = dict(np.load(cls.out / "fig5_members.npz", allow_pickle=False))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_exist_and_row_count(self):
        for name in ("fig5_sites.csv", "fig5_members.npz", "fig5_qc_summary.csv"):
            self.assertTrue((self.out / name).is_file(), name)
        # 4 original clear-sky sites x 3 cycles x 2 filters
        self.assertEqual(len(self.sites), 24)
        self.assertEqual(set(self.sites["original_mask"]), {1})
        self.assertEqual(set(self.sites["cycle"]), {0, 3, 6})
        self.assertEqual(set(self.sites["filter"]), {"EAKF", "QCF_RHF"})
        for col in mcc.SITE_COLUMNS:
            self.assertIn(col, self.sites.columns)

    def test_kept_qc_used_semantics(self):
        sub = self.sites[(self.sites["cycle"] == 0) & (self.sites["filter"] == "EAKF")]
        by_raw = sub.set_index("raw_id")
        self.assertEqual(int(by_raw.loc[1, "kept"]), 1)
        self.assertEqual(int(by_raw.loc[1, "qc"]), 2)
        self.assertEqual(int(by_raw.loc[1, "used"]), 1)
        self.assertEqual(int(by_raw.loc[2, "kept"]), 1)
        self.assertEqual(int(by_raw.loc[2, "qc"]), 7)
        self.assertEqual(int(by_raw.loc[2, "used"]), 0)
        self.assertEqual(int(by_raw.loc[3, "kept"]), 0)
        self.assertEqual(int(by_raw.loc[3, "qc"]), -1)
        self.assertEqual(int(by_raw.loc[3, "used"]), 0)
        self.assertEqual(int(by_raw.loc[5, "kept"]), 1)
        self.assertEqual(int(by_raw.loc[5, "qc"]), 2)

    def test_corr_matches_direct_calculation(self):
        sub = self.sites[(self.sites["cycle"] == 3) & (self.sites["filter"] == "QCF_RHF")]
        for _, row in sub.iterrows():
            x = _analytic_sst(3, "QCF_RHF", row.latitude, row.longitude)
            y = np.asarray([
                _hx_vector(3, "QCF_RHF", int(row.raw_id), m)
                for m in range(1, mcc.N_MEMBERS + 1)])
            expected_corr = float(np.corrcoef(x, y)[0, 1])
            self.assertAlmostEqual(float(row["corr"]), expected_corr, places=9)
            self.assertAlmostEqual(float(row["cov"]), float(np.cov(x, y, ddof=1)[0, 1]),
                                   places=8)

    def test_member_npz_paired_samples(self):
        z = self.npz
        n = len(self.sites)
        self.assertEqual(z["prior_om_tmp"].shape, (n, 50))
        self.assertEqual(z["hx"].shape, (n, 50))
        self.assertEqual(list(z["members"]), list(mcc.MEMBERS))
        np.testing.assert_array_equal(z["cycle"], self.sites["cycle"].to_numpy())
        np.testing.assert_array_equal(z["raw_id"], self.sites["raw_id"].to_numpy())
        # Each stored corr must be reproducible from the stored paired samples.
        for i in range(n):
            moments = mcc.paired_moments(z["prior_om_tmp"][i], z["hx"][i])
            self.assertAlmostEqual(moments.corr, float(z["corr"][i]), places=12)

    def test_cycle0_corr_identical_between_filters(self):
        c0 = self.sites[self.sites["cycle"] == 0]
        a = c0[c0["filter"] == "EAKF"].set_index("raw_id")["corr"]
        b = c0[c0["filter"] == "QCF_RHF"].set_index("raw_id")["corr"]
        self.assertTrue(np.array_equal(a.to_numpy(), b.to_numpy()))

    def test_xy_radius_use_nr_tc_center(self):
        for _, row in self.sites.iterrows():
            clat, clon, _ = plot_rmse.read_nr_tc_center(
                mcc.nr_tc_file(self.root, int(row["cycle"])))
            x, y = mwr_cache.relative_km(
                np.array([row["latitude"]]), np.array([row["longitude"]]), clat, clon)
            self.assertAlmostEqual(float(row["x"]), float(x[0]), places=10)
            self.assertAlmostEqual(float(row["y"]), float(y[0]), places=10)
            self.assertAlmostEqual(float(row["radius"]),
                                   float(np.hypot(x[0], y[0])), places=10)

    def test_summary_and_cycle0_obs_seq_compare(self):
        self.assertEqual(len(self.summary), 6)
        c0 = self.summary[self.summary["cycle"] == 0].iloc[0]
        self.assertEqual(int(c0["n_original_clear_sky"]), 4)
        self.assertEqual(int(c0["n_kept"]), 3)
        self.assertEqual(int(c0["n_rejected"]), 1)
        self.assertEqual(int(c0["n_dart_blocks"]), 3)
        self.assertEqual(int(c0["n_qc2"]), 2)
        self.assertEqual(int(c0["n_qc7"]), 1)
        self.assertEqual(int(c0["n_used"]), 2)
        self.assertIn("identical=True", self.stdout)

    def test_audit_mismatch_fails(self):
        audit = mcc.audit_path(self.root, "EAKF", 0)
        original = audit.read_text()
        try:
            lines = original.splitlines()
            header = lines[0].split(",")
            idx = header.index("sst_background_mean")
            fields = lines[1].split(",")
            fields[idx] = format(float(fields[idx]) + 0.01, ".12g")
            lines[1] = ",".join(fields)
            audit.write_text("\n".join(lines) + "\n")
            with self.assertRaises(mcc.CrossCorrError):
                mcc.compute_cycle_filter(self.root, "EAKF", 0)
        finally:
            audit.write_text(original)

    def test_cycle0_obs_seq_bytes_mismatch_detected(self):
        p = mcc.dart_obs_seq_out_path(self.root, "QCF_RHF", 0)
        original = p.read_bytes()
        try:
            p.write_bytes(original + b"x")
            cmp_result = mcc.compare_cycle0_obs_seq_out(self.root)
            self.assertFalse(cmp_result["identical"])
            self.assertEqual(cmp_result["sizes"][0] + 1, cmp_result["sizes"][1])
        finally:
            p.write_bytes(original)

    def test_cycle0_corr_assert_rejects_perturbation(self):
        results = [dict(r) for r in self.result["results"]]
        for r in results:
            if r["cycle"] == 0 and r["filter"] == "QCF_RHF":
                corr = r["corr"].copy()
                corr[0] += 1.0e-10
                r["corr"] = corr
        with self.assertRaises(mcc.CrossCorrError):
            mcc.assert_cycle0_corr_identical(results)

    def test_cli_main_creates_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli_out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mcc.main(["--root", str(self.root), "--out-dir", str(out)])
            self.assertTrue((out / "fig5_sites.csv").is_file())
            self.assertTrue((out / "fig5_members.npz").is_file())


if __name__ == "__main__":
    unittest.main()
