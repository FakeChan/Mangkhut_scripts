#!/usr/bin/env python3
"""Synthetic math/masking tests for pathway_audit.py."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_cache
import pathway_audit as pa
import plot_rmse

CLAT, CLON = 20.0, 120.0
OFF = np.arange(-10, 11) * 0.25
MLAT, MLON = np.meshgrid(CLAT + OFF, CLON + OFF, indexing="ij")
X, Y = mwr_cache.relative_km(MLAT, MLON, CLAT, CLON)
DIST = plot_rmse.latlon_distance_km(MLAT, MLON, CLAT, CLON)
DISK = DIST <= 150.0
CYCLES = (0, 3, 6)
TAGS = {0: "10_00_00", 3: "10_03_00", 6: "10_06_00"}
STAMPS = {0: "2018-09-10_00:00:00", 3: "2018-09-10_03:00:00",
          6: "2018-09-10_06:00:00"}
BAD_FIG = {"nr": (14, 10), "prior0": (7, 10), "analysis1": (8, 10),
           "increment0": (6, 10), "gain1": (10, 9)}
BAD_DART = {("EAKF", "pre"): (10, 11), ("QCF_RHF", "post"): (12, 10),
            ("EAKF", "output"): (9, 12), ("QCF_RHF", "output"): (13, 10)}


def write_geometry(path: Path, lats: np.ndarray, lons: np.ndarray,
                   psfc: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(path), "w") as nc:
        nc.createDimension("Time", 1)
        nc.createDimension("south_north", lats.shape[0])
        nc.createDimension("west_east", lats.shape[1])
        fields = [("XLAT", lats), ("XLONG", lons)]
        if psfc is not None:
            fields.append(("PSFC", psfc))
        for name, arr in fields:
            var = nc.createVariable(name, "f8", ("Time", "south_north", "west_east"))
            var[0] = arr


def write_dart(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(str(path), "w") as nc:
        nc.createDimension("Time", 1)
        nc.createDimension("ocean_layer_stag", 2)
        nc.createDimension("south_north", arr.shape[0])
        nc.createDimension("west_east", arr.shape[1])
        var = nc.createVariable(
            "OM_TMP", "f8", ("Time", "ocean_layer_stag", "south_north", "west_east"))
        var[0, 0] = arr
        var[0, 1] = np.full(arr.shape, -999.0)


def _disk_nan(arr: np.ndarray) -> np.ndarray:
    return np.where(DISK, arr, np.nan)


def build_fixture(root: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    nr_lat_axis = CLAT + np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    nr_lon_axis = CLON + np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    nr_lat, nr_lon = np.meshgrid(nr_lat_axis, nr_lon_axis, indexing="ij")
    nr_psfc = 100000.0 - 10000.0 * np.exp(
        -((nr_lat - CLAT) ** 2 + (nr_lon - CLON) ** 2) / 0.01)
    for hour in CYCLES:
        write_geometry(root / "NR_wrfout" / "2domain"
                       / f"wrfout_d02_{STAMPS[hour]}", nr_lat, nr_lon, nr_psfc)
        write_geometry(root / pa.EXPERIMENT / "EAKF" / "analysis" / TAGS[hour]
                       / "analysis_d02.mem001", MLAT, MLON)

    rows = np.where(DISK.any(axis=1))[0]
    cols = np.where(DISK.any(axis=0))[0]
    ys = slice(int(rows[0]), int(rows[-1]) + 1)
    xs = slice(int(cols[0]), int(cols[-1]) + 1)
    data = {}
    for hour in CYCLES:
        nr_full = 298.0 + 0.02 * X - 0.015 * Y + 0.00004 * X * Y
        raws, anas, incs, gains = [], [], [], []
        for fi in range(2):
            err = (0.9 + 0.07 * hour + 0.12 * fi) + 0.004 * X - 0.0025 * Y
            raw = nr_full + err
            alpha = (1.0 + 0.010 * X - 0.002 * Y + 0.03 * hour if fi == 0
                     else 0.8 + 0.008 * X + 0.003 * Y + 0.04 * hour)
            inc = -alpha * err
            ana = raw + inc
            raws.append(raw)
            anas.append(ana)
            incs.append(inc)
            gains.append((raw - nr_full) ** 2 - (ana - nr_full) ** 2)

        nr_fig = _disk_nan(nr_full)
        nr_fig[BAD_FIG["nr"]] = np.nan
        prior_fig = np.stack([_disk_nan(raws[0]), _disk_nan(raws[1])])
        prior_fig[0][BAD_FIG["prior0"]] = np.nan
        analysis_fig = np.stack([_disk_nan(anas[0]), _disk_nan(anas[1])])
        analysis_fig[1][BAD_FIG["analysis1"]] = np.nan
        increment_fig = np.stack([_disk_nan(incs[0]), _disk_nan(incs[1])])
        increment_fig[0][BAD_FIG["increment0"]] = np.nan
        gain_fig = np.stack([_disk_nan(gains[0]), _disk_nan(gains[1])])
        gain_fig[1][BAD_FIG["gain1"]] = np.nan

        np.savez(out_dir / f"fig6_{hour:02d}.npz",
                 x=X[ys, xs], y=Y[ys, xs], nr=nr_fig[ys, xs],
                 prior=prior_fig[:, ys, xs], analysis=analysis_fig[:, ys, xs],
                 increment=increment_fig[:, ys, xs], gain=gain_fig[:, ys, xs])

        dart = {}
        for fi, filt in enumerate(pa.FILTERS):
            pre = raws[fi] + (0.02 * (fi + 1) + 0.001 * hour + 0.0005 * X)
            post = anas[fi] + (-0.03 * (fi + 1) + 0.002 * hour + 0.0004 * Y)
            output = anas[fi] + (0.01 * (fi + 1) - 0.0003 * X + 0.0002 * hour)
            fields = {"pre": pre, "post": post, "output": output}
            for (bad_filt, key), idx in BAD_DART.items():
                if bad_filt == filt:
                    fields[key] = fields[key].copy()
                    fields[key][idx] = np.nan
            dart[filt] = fields
            for key, fname in pa.DART_FILES.items():
                path = (root / pa.EXPERIMENT / filt / "dart" / TAGS[hour]
                        / "ocean" / "work" / fname)
                write_dart(path, fields[key])
        data[hour] = {"nr": nr_fig, "prior": prior_fig,
                      "analysis": analysis_fig, "increment": increment_fig,
                      "gain": gain_fig, "dart": dart}
    return data


def expected_rows(data: dict) -> dict:
    out = {}
    for hour in CYCLES:
        f = data[hour]
        valid = np.isfinite(f["nr"])
        for arr in (f["prior"], f["analysis"], f["increment"], f["gain"]):
            for fi in range(2):
                valid &= np.isfinite(arr[fi])
        for filt in pa.FILTERS:
            for key in pa.DART_FILES:
                valid &= np.isfinite(f["dart"][filt][key])
        for region, lo, hi in pa.REGIONS:
            rmask = valid & (DIST <= hi) & (DIST > lo if lo > 0 else True)
            n = int(rmask.sum())
            nr = f["nr"][rmask]
            qcf_better = float(np.mean(
                (f["analysis"][1][rmask] - nr) ** 2
                < (f["analysis"][0][rmask] - nr) ** 2)) if n else np.nan
            for fi, filt in enumerate(pa.FILTERS):
                raw = f["prior"][fi][rmask]
                ana = f["analysis"][fi][rmask]
                gain = f["gain"][fi][rmask]
                inc = f["increment"][fi][rmask]
                pre = f["dart"][filt]["pre"][rmask]
                post = f["dart"][filt]["post"][rmask]
                output = f["dart"][filt]["output"][rmask]

                def mse(a):
                    return float(np.mean((a - nr) ** 2))

                mr, mp, mpo, ma = mse(raw), mse(pre), mse(post), mse(ana)
                g1, g2, g3 = mr - mp, mp - mpo, mpo - ma
                total = mr - ma
                aligned = inc * (nr - raw) > 0.0
                out[(hour, region, filt)] = {
                    "npoints": n,
                    "rmse_raw_prior": float(np.sqrt(mr)),
                    "rmse_preassim": float(np.sqrt(mp)),
                    "rmse_postassim": float(np.sqrt(mpo)),
                    "rmse_output": float(np.sqrt(mse(output))),
                    "rmse_analysis": float(np.sqrt(ma)),
                    "mean_mse_gain_raw_to_pre": g1,
                    "mean_mse_gain_pre_to_post": g2,
                    "mean_mse_gain_post_to_analysis": g3,
                    "mean_mse_gain_total": total,
                    "additivity_residual": total - (g1 + g2 + g3),
                    "additivity_ok": True,
                    "rms_output_vs_analysis": float(np.sqrt(np.mean((output - ana) ** 2))),
                    "rms_increment": float(np.sqrt(np.mean(inc ** 2))),
                    "correct_sign_fraction": float(np.mean(aligned)),
                    "overshoot_fraction": float(np.mean(aligned & (gain < 0.0))),
                    "improved_fraction": float(np.mean(gain > 0.0)),
                    "qcf_analysis_better_fraction": qcf_better,
                }
    return out


class PathwayAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "root"
        cls.out_dir = Path(cls.tmp.name) / "out"
        cls.data = build_fixture(cls.root, cls.out_dir)
        cls.csv_path = pa.main(["--root", str(cls.root),
                                "--out-dir", str(cls.out_dir)])
        cls.df = pd.read_csv(cls.csv_path)
        cls.expected = expected_rows(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_schema_rows_and_common_mask(self):
        self.assertEqual(self.csv_path.name, "fig6_stage_audit.csv")
        self.assertEqual(list(self.df.columns), pa.COLUMNS)
        self.assertEqual(len(self.df), len(CYCLES) * len(pa.REGIONS) * 2)
        for (hour, region), sub in self.df.groupby(["cycle", "region"], sort=False):
            self.assertEqual(list(sub["filter"]), list(pa.FILTERS))
            self.assertEqual(int(sub["npoints"].iloc[0]), int(sub["npoints"].iloc[1]))
            exp = self.expected[(int(hour), region, "EAKF")]
            self.assertEqual(int(sub["npoints"].iloc[0]), exp["npoints"])
            self.assertEqual(float(sub["nearest_domain_edge_km"].iloc[0]),
                             float(sub["nearest_domain_edge_km"].iloc[1]))
        # Injected single-field NaNs must remove cells from the shared mask.
        for hour in CYCLES:
            geom_n = int((DIST <= 50.0).sum())
            n = int(self.df[(self.df["cycle"] == hour)
                            & (self.df["region"] == "0-50km")]["npoints"].iloc[0])
            self.assertLess(n, geom_n)
            exp = self.expected[(hour, "0-50km", "EAKF")]["npoints"]
            self.assertEqual(n, exp)

    def test_geometry_edge_distance_and_xy_verification(self):
        elats = np.concatenate((MLAT[0, :], MLAT[-1, :],
                                MLAT[1:-1, 0], MLAT[1:-1, -1]))
        elons = np.concatenate((MLON[0, :], MLON[-1, :],
                                MLON[1:-1, 0], MLON[1:-1, -1]))
        edge = float(np.min(plot_rmse.latlon_distance_km(
            elats, elons, CLAT, CLON)))
        np.testing.assert_allclose(self.df["nearest_domain_edge_km"], edge,
                                   rtol=0, atol=1e-12)
        path = self.out_dir / "fig6_00.npz"
        fig = pa.load_fig6(path)
        geom = pa.reconstruct_geometry(self.root, 0, fig, path)
        self.assertEqual(geom["slice"], (slice(5, 16), slice(5, 16)))
        bad = dict(fig)
        bad["x"] = fig["x"] + 0.1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            pa.reconstruct_geometry(self.root, 0, bad, path)

    def test_stage_metrics_additivity_and_output_alignment(self):
        cols = ("rmse_raw_prior", "rmse_preassim", "rmse_postassim",
                "rmse_output", "rmse_analysis", "mean_mse_gain_raw_to_pre",
                "mean_mse_gain_pre_to_post", "mean_mse_gain_post_to_analysis",
                "mean_mse_gain_total", "additivity_residual",
                "rms_output_vs_analysis")
        for row in self.df.itertuples(index=False):
            exp = self.expected[(int(row.cycle), row.region, row.filter)]
            for col in cols:
                self.assertTrue(
                    np.isclose(getattr(row, col), exp[col], rtol=1e-12, atol=1e-12),
                    f"{row.cycle} {row.region} {row.filter} {col}")
            self.assertTrue(bool(row.additivity_ok))
            self.assertLess(abs(row.additivity_residual), 1e-12)
            self.assertAlmostEqual(
                row.mean_mse_gain_total,
                row.mean_mse_gain_raw_to_pre + row.mean_mse_gain_pre_to_post
                + row.mean_mse_gain_post_to_analysis, places=12)

    def test_increment_fractions_and_qcf_advantage(self):
        cols = ("rms_increment", "correct_sign_fraction", "overshoot_fraction",
                "improved_fraction", "qcf_analysis_better_fraction")
        for row in self.df.itertuples(index=False):
            exp = self.expected[(int(row.cycle), row.region, row.filter)]
            for col in cols:
                self.assertTrue(
                    np.isclose(getattr(row, col), exp[col], rtol=1e-12, atol=1e-12),
                    f"{row.cycle} {row.region} {row.filter} {col}")
        for (hour, region), sub in self.df.groupby(["cycle", "region"], sort=False):
            vals = sub["qcf_analysis_better_fraction"].to_numpy()
            self.assertEqual(vals[0], vals[1])
        self.assertTrue((self.df["overshoot_fraction"] > 0.0).any())
        self.assertTrue((self.df["correct_sign_fraction"] < 1.0).any())
        q = self.df["qcf_analysis_better_fraction"]
        self.assertTrue(((q > 0.0) & (q < 1.0)).any())


if __name__ == "__main__":
    unittest.main()
