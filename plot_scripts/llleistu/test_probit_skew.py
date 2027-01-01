"""Synthetic unittest suite for probit_skew.py (no pathway_audit or real data)."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import probit_skew as ps


class TestMoments(unittest.TestCase):
    def test_population_moments_and_skew_sign(self):
        members = np.array([
            [0.0, 10.0, 5.0],
            [0.0, 0.0, 5.0],
            [0.0, 10.0, 5.0],
            [0.0, 10.0, 5.0],
            [10.0, 0.0, 5.0],
        ])
        mean, sigma, skew = ps.member_moments(members)
        exp_mean = members.mean(axis=0)
        m2 = ((members - exp_mean) ** 2).mean(axis=0)
        m3 = ((members - exp_mean) ** 3).mean(axis=0)
        exp_sigma = np.sqrt(m2)
        exp_skew = m3 / exp_sigma**3
        np.testing.assert_allclose(mean[:2], exp_mean[:2])
        np.testing.assert_allclose(sigma[:2], exp_sigma[:2])
        np.testing.assert_allclose(skew[:2], exp_skew[:2])
        self.assertGreater(skew[0], 0.0)
        self.assertLess(skew[1], 0.0)
        self.assertEqual(sigma[2], 0.0)
        self.assertTrue(np.isnan(skew[2]))

    def test_ddof0_and_nonfinite_members(self):
        mean, sigma, skew = ps.member_moments(np.array([[0.0], [10.0]]))
        np.testing.assert_allclose(mean, [5.0])
        np.testing.assert_allclose(sigma, [5.0])  # ddof=0, not 7.071
        np.testing.assert_allclose(skew, [0.0])
        _, sigma_bad, skew_bad = ps.member_moments(
            np.array([[1.0, np.nan], [1.0, 1.0], [1.0, 2.0]])
        )
        self.assertEqual(sigma_bad[0], 0.0)
        self.assertTrue(np.isnan(skew_bad[0]))
        self.assertTrue(np.isnan(skew_bad[1]))


class TestValidationAndAnalysis(unittest.TestCase):
    def test_mismatch_tolerance_and_nonfinite_abort(self):
        mean = np.ones((2, 2))
        prior = mean.copy()
        mask = np.ones((2, 2), dtype=bool)
        self.assertEqual(ps.validate_raw_mean(mean, prior, mask), 0.0)
        ps.validate_raw_mean(mean, prior + 4.9e-6, mask)
        with self.assertRaises(ValueError):
            ps.validate_raw_mean(mean, prior + 5.1e-6, mask)
        with self.assertRaises(ValueError):
            ps.validate_raw_mean(mean, prior, mask[:1])  # actual shape mismatch
        bad_prior = prior.copy()
        bad_prior[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ps.validate_raw_mean(mean, bad_prior, mask)
        bad_mean = mean.copy()
        bad_mean[0, 0] = np.inf
        with self.assertRaises(ValueError):
            ps.validate_raw_mean(bad_mean, prior, mask)

    def _case(self):
        skew = np.array([-1.2, -0.7, -0.2, 0.3, 1.0, np.nan, 0.4, 9.9])
        sigma = np.array([1.0, 2.0, 1.0, 4.0, 2.0, 0.0, 1.0, 0.0])
        delta = np.array([0.2, -0.4, 0.6, 1.6, -0.2, 0.5, 0.3, 9.0])
        raw_q = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
        pre_q = raw_q + delta
        raw_eakf = np.full(8, 20.0)
        pre_eakf = raw_eakf + np.array([0.5, -0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5])
        nr = np.array([10.1, 11.0, 12.2, 12.5, 14.1, 15.1, np.nan, np.nan])
        mask = (np.array([True] * 7 + [False])).reshape(2, 4)
        shape = (2, 4)
        return dict(
            h=3, raw_q=raw_q.reshape(shape), pre_q=pre_q.reshape(shape),
            sigma=sigma.reshape(shape), skew=skew.reshape(shape),
            raw_eakf=raw_eakf.reshape(shape), pre_eakf=pre_eakf.reshape(shape),
            nr=nr.reshape(shape), mask=mask,
        )

    def test_stats_sign_zero_spread_and_nonfinite(self):
        case = self._case()
        res = ps.analyze_cycle(**case)
        sk = case["skew"].ravel()[:5]
        sg = case["sigma"].ravel()[:5]
        dl = (case["pre_q"] - case["raw_q"]).ravel()[:5]
        eakf = (case["pre_eakf"] - case["raw_eakf"]).ravel()[:5]
        raw, pre, nr = (case[k].ravel()[:5] for k in ("raw_q", "pre_q", "nr"))
        self.assertEqual(res["N"], 5)
        self.assertEqual(res["n_zero_spread"], 1)
        self.assertEqual(res["n_nonfinite"], 1)
        self.assertEqual(res["n_mask"], 7)
        self.assertEqual(len(res["skew"]), 5)
        self.assertEqual(int(res["valid_mask"].sum()), 5)
        np.testing.assert_allclose(res["mean_skew"], sk.mean())
        np.testing.assert_allclose(res["mean_delta_K"], dl.mean())
        self.assertGreater(res["mean_delta_K"], 0.0)
        np.testing.assert_allclose(res["fraction_negative"], np.mean(dl < 0.0))
        np.testing.assert_allclose(res["fraction_negative"], 0.4)
        np.testing.assert_allclose(res["mean_eakf_delta_K"], eakf.mean())
        exp_raw = np.mean((raw - nr) ** 2)
        exp_pre = np.mean((pre - nr) ** 2)
        np.testing.assert_allclose(res["mse_raw"], exp_raw)
        np.testing.assert_allclose(res["mse_pre"], exp_pre)
        np.testing.assert_allclose(res["delta_mse"], exp_pre - exp_raw)
        self.assertGreater(res["delta_mse"], 0.0)
        np.testing.assert_allclose(res["r_skew_shift"], np.corrcoef(sk, dl)[0, 1])
        np.testing.assert_allclose(
            res["r_skew_std_shift"], np.corrcoef(sk, dl / sg)[0, 1]
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cycle.npz"
            ps.save_cycle_npz(res, path)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(z["delta_K"].shape, (5,))
                self.assertEqual(z["mask"].shape, (2, 4))
                np.testing.assert_allclose(z["delta_K"], dl)
                np.testing.assert_allclose(z["raw_q"], raw)
                self.assertEqual(int(z["N"]), 5)

    def test_bins_edges_stats_and_empty_bins(self):
        skew = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, -0.75, -0.25, -1.5])
        delta = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        std = delta * 0.1
        df = ps.summarize_bins(skew, delta, std, h=3)
        self.assertEqual(list(df["bin"]), list(ps.SKEW_BINS))
        self.assertEqual(df["N"].tolist(), [2, 2, 2, 2])
        groups = {
            "<-1": [0, 7], "-1:-0.5": [1, 5], "-0.5:0": [2, 6], ">=0": [3, 4]
        }
        for _, row in df.iterrows():
            idx = groups[row["bin"]]
            d, s, x = delta[idx], std[idx], skew[idx]
            self.assertEqual(row["N"], 2)
            np.testing.assert_allclose(row["median_skew"], np.median(x))
            np.testing.assert_allclose(row["mean"], d.mean())
            np.testing.assert_allclose(row["median"], np.median(d))
            np.testing.assert_allclose(row["q25"], np.percentile(d, 25))
            np.testing.assert_allclose(row["q75"], np.percentile(d, 75))
            np.testing.assert_allclose(row["mean_std"], s.mean())
            np.testing.assert_allclose(row["median_std"], np.median(s))
            np.testing.assert_allclose(row["q25_std"], np.percentile(s, 25))
            np.testing.assert_allclose(row["q75_std"], np.percentile(s, 75))
        empty = ps.summarize_bins(np.array([-2.0]), np.array([1.0]),
                                  np.array([0.5]), h=0)
        self.assertEqual(empty["N"].tolist(), [1, 0, 0, 0])
        self.assertTrue(np.isnan(empty.loc[1, "median"]))
        self.assertTrue(np.isnan(empty.loc[3, "q25_std"]))
        res = ps.analyze_cycle(**self._case())
        bf = ps.bins_frame(res)
        self.assertEqual(bf["h"].tolist(), [3, 3, 3, 3])
        self.assertEqual(int(bf["N"].sum()), res["N"])


class TestCache(unittest.TestCase):
    def test_cache_invalidation_atomic_and_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paths = [tmp / f"mem{i}" for i in range(3)]
            for p, text in zip(paths, ["0", "1", "3"]):
                p.write_text(text)
            t0 = 1_700_000_000_000_000_000
            for p in paths:
                os.utime(p, ns=(t0, t0))

            calls = []

            def reader(p, ys, xs):
                calls.append(str(p))
                v = float(Path(p).read_text())
                return v + np.arange(6, dtype=float).reshape(2, 3)

            ys, xs = slice(0, 2), slice(0, 3)
            geom = {"slice": (ys, xs), "dist": np.zeros((2, 3))}
            cache = tmp / "cache" / "moments_h00.npz"

            def get(geom_arg=geom, refresh=False):
                return ps.cached_member_moments(
                    paths, geom_arg["slice"][0], geom_arg["slice"][1],
                    geom_arg, cache, refresh=refresh, reader=reader,
                )

            def expected(vals):
                v = np.asarray(vals, dtype=float)
                mu = v.mean()
                sd = np.sqrt(np.mean((v - mu) ** 2))
                sk = np.mean((v - mu) ** 3) / sd**3
                grid = np.arange(6, dtype=float).reshape(2, 3)
                return mu + grid, sd, sk

            r1 = get()
            self.assertFalse(r1["cache_hit"])
            self.assertEqual(len(calls), 3)
            self.assertTrue(cache.is_file())
            mu, sd, sk = expected([0, 1, 3])
            np.testing.assert_allclose(r1["mean"], mu)
            np.testing.assert_allclose(r1["sigma"], sd)
            np.testing.assert_allclose(r1["skew"], sk)
            with np.load(cache, allow_pickle=False) as z:
                self.assertEqual(z["paths"].tolist(), [str(p.resolve()) for p in paths])
                self.assertEqual(z["sizes"].tolist(), [1, 1, 1])
                self.assertEqual(z["mtimes"].tolist(), [t0, t0, t0])
                self.assertIn("geom", z.files)

            r2 = get()
            self.assertTrue(r2["cache_hit"])
            self.assertEqual(len(calls), 3)
            np.testing.assert_allclose(r2["mean"], r1["mean"])

            os.utime(paths[1], ns=(t0 + 1, t0 + 1))  # mtime_ns only
            r3 = get()
            self.assertFalse(r3["cache_hit"])
            self.assertEqual(len(calls), 6)
            np.testing.assert_allclose(r3["mean"], mu)

            paths[0].write_text("10")  # size change, restore old mtime
            os.utime(paths[0], ns=(t0, t0))
            r4 = get()
            self.assertFalse(r4["cache_hit"])
            self.assertEqual(len(calls), 9)
            mu2, sd2, sk2 = expected([10, 1, 3])
            np.testing.assert_allclose(r4["mean"], mu2)
            np.testing.assert_allclose(r4["skew"], sk2)
            with np.load(cache, allow_pickle=False) as z:
                self.assertEqual(z["sizes"].tolist(), [2, 1, 1])

            geom_slice = {"slice": (slice(1, 2), slice(0, 3)),
                          "dist": np.zeros((2, 3))}
            r5 = get(geom_slice)
            self.assertFalse(r5["cache_hit"])
            self.assertEqual(len(calls), 12)
            geom_dist = {"slice": (ys, xs), "dist": np.ones((2, 3))}
            r6 = get(geom_dist)
            self.assertFalse(r6["cache_hit"])
            self.assertEqual(len(calls), 15)

            r7 = get(geom_dist, refresh=True)
            self.assertFalse(r7["cache_hit"])
            self.assertEqual(len(calls), 18)
            r8 = get(geom_dist)
            self.assertTrue(r8["cache_hit"])
            self.assertEqual(len(calls), 18)

            cache.write_bytes(b"not a zip file")
            r9 = get(geom_dist)
            self.assertFalse(r9["cache_hit"])
            self.assertEqual(len(calls), 21)
            self.assertEqual(
                sorted(p.name for p in cache.parent.iterdir()),
                ["moments_h00.npz"],
            )


class TestLoaderAndNetCDF(unittest.TestCase):
    def test_load_cycle_local_import_paths_cache_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            root, pathway, out_dir = tmp / "root", tmp / "pathway", tmp / "out"
            h = 3
            paths = ps.member_paths(root, h)
            self.assertEqual(len(paths), 50)
            self.assertTrue(paths[0].as_posix().endswith(
                "oceanAssim1Run1/QCF_RHF/wrfout/10_00_00/001/"
                "wrfout_d02_2018-09-10_03:00:00"
            ))
            self.assertTrue(paths[-1].as_posix().endswith(
                "/050/wrfout_d02_2018-09-10_03:00:00"
            ))
            for p in paths:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")
            self.assertTrue(ps.member_paths(root, 0)[0].as_posix().endswith(
                "oceanAssim0Run1/QCF_RHF/analysis/10_00_00/analysis_d02.mem001"
            ))
            self.assertTrue(ps.member_paths(root, 6)[-1].as_posix().endswith(
                "wrfout/10_03_00/050/wrfout_d02_2018-09-10_06:00:00"
            ))

            shape = (2, 3)
            offsets = np.array([-1.0] * 40 + [2.0] * 10)
            offsets -= offsets.mean()
            scale = np.array([[0.0, 1.0, 2.0], [0.5, 1.5, 3.0]])
            base = np.array([[10.0, 11.0, 12.0], [13.0, 14.0, 15.0]])
            fields = {
                p.resolve(): base + offsets[i] * scale
                for i, p in enumerate(paths)
            }
            calls = []

            def fake_reader(path, ys_arg, xs_arg):
                calls.append(Path(path).resolve())
                return fields[Path(path).resolve()]

            ys, xs = slice(1, 3), slice(0, 3)
            dist_full = np.full((4, 5), 100.0)
            dist_full[2, 2] = 200.0  # crop-local [1, 2] is outside 150 km
            raw_q = base.copy()
            raw_eakf = base - 1.0
            pre_eakf = raw_eakf + 0.2
            pre_q = base + 0.1 * scale
            nr = base + 0.05
            fig = {
                "nr": nr,
                "prior": np.stack([raw_eakf, raw_q]),
                "analysis": np.zeros((2, 2, 3)),
            }
            seen = {}

            def load_fig6(path_arg):
                seen["fig_path"] = path_arg
                return fig

            def reconstruct_geometry(root_arg, h_arg, fig_arg, fig_path_arg):
                seen["geom"] = (root_arg, h_arg)
                seen["geom_fig_path"] = fig_path_arg
                return {"slice": (ys, xs), "dist": dist_full}

            def load_dart_crops(root_arg, h_arg, geom_arg):
                return {"EAKF": {"pre": pre_eakf}, "QCF_RHF": {"pre": pre_q}}

            fake_mod = types.ModuleType("pathway_audit")
            fake_mod.load_fig6 = load_fig6
            fake_mod.reconstruct_geometry = reconstruct_geometry
            fake_mod.load_dart_crops = load_dart_crops
            fake_mod.all_field_mask = lambda fig_arg, dart_arg: np.ones(shape, bool)

            with patch.dict(sys.modules, {"pathway_audit": fake_mod}), \
                    patch.object(ps, "read_om_tmp", fake_reader):
                d1 = ps.load_cycle_inputs(root, pathway, h, out_dir)
                self.assertEqual(seen["fig_path"], pathway / "fig6_03.npz")
                self.assertEqual(seen["geom"], (root, 3))
                self.assertEqual(seen["geom_fig_path"], pathway / "fig6_03.npz")
                self.assertFalse(d1["cache_hit"])
                self.assertEqual(len(calls), 50)
                self.assertEqual(int(d1["mask"].sum()), 5)
                self.assertTrue((out_dir / "cache" / "moments_h03.npz").is_file())
                self.assertTrue(np.isnan(d1["skew"][0, 0]))  # zero spread on mask
                np.testing.assert_allclose(d1["raw_q"], raw_q, atol=1e-12)

                res = ps.analyze_cycle(
                    h=h, raw_q=d1["raw_q"], pre_q=d1["pre_q"], sigma=d1["sigma"],
                    skew=d1["skew"], raw_eakf=d1["raw_eakf"],
                    pre_eakf=d1["pre_eakf"], nr=d1["nr"], mask=d1["mask"],
                )
                self.assertEqual(res["N"], 4)
                self.assertEqual(res["n_zero_spread"], 1)
                self.assertEqual(res["n_nonfinite"], 0)
                self.assertEqual(res["n_mask"], 5)

                d2 = ps.load_cycle_inputs(root, pathway, h, out_dir)
                self.assertTrue(d2["cache_hit"])
                self.assertEqual(len(calls), 50)
                d3 = ps.load_cycle_inputs(root, pathway, h, out_dir, refresh=True)
                self.assertFalse(d3["cache_hit"])
                self.assertEqual(len(calls), 100)

                fig["prior"] = np.stack([raw_eakf, raw_q + 6e-6])
                with self.assertRaises(ValueError):
                    ps.load_cycle_inputs(root, pathway, h, out_dir, refresh=True)

    def test_read_om_tmp_real_netcdf4(self):
        try:
            import netCDF4
        except ImportError:
            self.skipTest("netCDF4 unavailable")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "member.nc"
            with netCDF4.Dataset(path, "w") as ds:
                for name, size in (("t", 1), ("z", 1), ("y", 3), ("x", 4)):
                    ds.createDimension(name, size)
                var = ds.createVariable("OM_TMP", "f8", ("t", "z", "y", "x"))
                var[:] = np.arange(12, dtype=np.float64).reshape(1, 1, 3, 4)
            arr = ps.read_om_tmp(path, slice(1, 3), slice(0, 2))
            self.assertEqual(arr.dtype, np.float64)
            self.assertEqual(arr.shape, (2, 2))
            np.testing.assert_allclose(arr, [[4.0, 5.0], [8.0, 9.0]])


class TestSmokeOutputs(unittest.TestCase):
    def _results(self):
        out = []
        for k, h in enumerate(ps.CYCLES):
            rng = np.random.default_rng(100 + k)
            shape = (10, 21)
            skew = rng.normal(-0.2, 0.6, shape)
            skew[0, 0], skew[0, 1], skew[0, 2] = -4.5, 6.0, 0.0
            sigma = rng.uniform(0.05, 0.8, shape)
            sigma[0, 0] = sigma[0, 1] = 0.05
            delta = 0.3 * skew * sigma + rng.normal(0.0, 0.05, shape)
            delta[0, 0], delta[0, 1] = 5.0, -3.0  # outliers in K and normalized shift
            raw_q = rng.normal(290.0, 1.0, shape)
            raw_eakf = rng.normal(290.0, 1.0, shape)
            out.append(ps.analyze_cycle(
                h=h, raw_q=raw_q, pre_q=raw_q + delta, sigma=sigma, skew=skew,
                raw_eakf=raw_eakf, pre_eakf=raw_eakf + rng.normal(0.02, 0.1, shape),
                nr=raw_q + rng.normal(0.0, 0.2, shape), mask=np.ones(shape, bool),
            ))
        return out

    def test_synthetic_outputs_and_plot(self):
        results = self._results()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            got = ps.write_outputs(results, out)
            summary = pd.read_csv(out / "summary.csv")
            bins = pd.read_csv(out / "bins.csv")
            self.assertEqual(list(summary.columns), ps.SUMMARY_COLUMNS)
            self.assertEqual(summary["h"].tolist(), [0, 3, 6])
            self.assertEqual(len(summary), 3)
            self.assertEqual(len(bins), 12)
            self.assertEqual(bins["bin"].tolist(), list(ps.SKEW_BINS) * 3)
            np.testing.assert_allclose(summary["N"], [r["N"] for r in results])
            for r in results:
                path = out / f"probit_skew_h{r['h']:02d}.npz"
                self.assertTrue(path.is_file())
                with np.load(path, allow_pickle=False) as z:
                    self.assertEqual(z["skew"].shape, (r["N"],))
                    self.assertEqual(z["mask"].shape, (10, 21))
                    np.testing.assert_allclose(z["delta_K"], r["delta_K"])

            pdf = out / "fig_probit_skew.pdf"
            png = out / "fig_probit_skew.png"
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            png_bytes = png.read_bytes()
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(pdf.stat().st_size, 20000)
            self.assertGreater(png.stat().st_size, 20000)
            phys = png_bytes.find(b"pHYs")
            if phys >= 0:
                ppm = int.from_bytes(png_bytes[phys + 4:phys + 8], "big")
                self.assertAlmostEqual(ppm, 7874, delta=1)  # 200 dpi

            rngs = got["ranges"]
            all_skew = np.concatenate([r["skew"] for r in results])
            all_shift = np.concatenate([r["delta_K"] * 1000.0 for r in results])
            all_std = np.concatenate([r["std_shift"] for r in results])
            for key, vals in (("x", all_skew), ("y_shift_mK", all_shift),
                              ("y_std_shift", all_std)):
                lo, hi = rngs[key]
                self.assertLessEqual(lo, vals.min())
                self.assertGreaterEqual(hi, vals.max())
            self.assertGreaterEqual(rngs["count_vmax"], 2)

            fig, info = ps.make_figure(results)
            try:
                self.assertEqual(len(fig.axes), 8)  # 6 panels + 2 row colorbars
                self.assertEqual(info["count_vmax"], rngs["count_vmax"])
            finally:
                import matplotlib.pyplot as plt
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
