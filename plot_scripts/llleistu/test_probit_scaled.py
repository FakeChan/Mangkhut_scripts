import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import plot_probit_scaled as pps


class FakeAudit:
    def __init__(self, mask, L, pre_q, pre_shift=0.0):
        self.calls = []
        self.payload = {"fig": True}
        self.L2d = np.full(mask.shape, np.nan)
        self.pre2d = np.full(mask.shape, np.nan)
        self.L2d[mask] = np.asarray(L, dtype=float)
        self.pre2d[mask] = np.asarray(pre_q, dtype=float) + pre_shift

    def load_fig6(self, p):
        self.calls.append(("load_fig6", Path(p)))
        return self.payload

    def reconstruct_geometry(self, root, h, data, p):
        self.calls.append(("reconstruct_geometry", Path(root), h, data, Path(p)))
        return {"slice": (slice(None), slice(None))}

    def read_om_tmp_surface(self, path):
        path = Path(path)
        self.calls.append(("read_om_tmp_surface", path))
        if path.name == "preassim_priorinf_mean_d02.nc":
            return self.L2d
        if path.name == "preassim_mean_d02.nc":
            return self.pre2d
        raise KeyError(path)


class PlotProbitScaledTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, False, True], [False, True, True]])
        self.L = np.array([1.2, 1.5, 1.8, 2.0])
        self.pre_q = np.array([0.1, -0.2, 0.3, 0.4])

    def test_scaling_stats(self):
        skew = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.3, -0.7, 0.8])
        L = np.array([1.2, 1.5, 2.0, 1.3, 1.8, 1.1, 2.5, 1.4])
        std = np.array([-0.25, -0.12, 0.04, 0.18, 0.42, 0.09, -0.2, 0.31])
        st = pps.scaling_stats(skew, std, L)
        self.assertEqual(st["N"], len(skew))
        self.assertAlmostEqual(st["Lmin"], float(L.min()))
        self.assertAlmostEqual(st["Lmax"], float(L.max()))
        self.assertAlmostEqual(st["Lmean"], float(L.mean()))
        ys, yl = std / (np.sqrt(L) - 1.0), std / (L - 1.0)
        np.testing.assert_allclose(st["y_sqrtL"], ys)
        np.testing.assert_allclose(st["y_L"], yl)
        for key, y in [("r_std_shift", std), ("r_sqrtL", ys), ("r_L", yl)]:
            self.assertAlmostEqual(
                st[key], float(np.corrcoef(skew, y)[0, 1]), places=12)

    def test_rejects_bad_values_and_shapes(self):
        with self.assertRaises(ValueError):
            pps.scaling_stats([1.0, 2.0], [0.1, 0.2], [1.0, 1.5])
        with self.assertRaises(ValueError):
            pps.scaling_stats([1.0, np.nan], [0.1, 0.2], [1.5, 2.0])
        with self.assertRaises(ValueError):
            pps.scaling_stats([1.0, 2.0], [0.1], [1.5, 2.0])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            common = dict(valid_mask=self.mask, pre_q=self.pre_q)
            np.savez(out / "probit_skew_h00.npz", skew=np.arange(4.0),
                     std_shift=np.ones(3), **common)
            with self.assertRaises(ValueError):
                pps.load_cycle(out, 0)
            np.savez(out / "probit_skew_h00.npz",
                     skew=np.array([0.0, 1.0, 2.0, np.nan]),
                     std_shift=np.ones(4), **common)
            with self.assertRaises(ValueError):
                pps.load_cycle(out, 0)

    def test_loader_alignment_and_bad_lambda(self):
        root, pathway = Path("/tmp/synthetic_root"), Path("/tmp/synthetic_pathway")
        fake = FakeAudit(self.mask, self.L, self.pre_q)
        L = pps.load_L(root, 3, self.mask, self.pre_q, pathway, audit=fake)
        np.testing.assert_allclose(L, self.L)
        p = pathway / "fig6_03.npz"
        self.assertIn(("load_fig6", p), fake.calls)
        self.assertIn(("reconstruct_geometry", root, 3, fake.payload, p), fake.calls)
        work = (root / "oceanAssim1Run1" / "QCF_RHF" / "dart" /
                "10_03_00" / "ocean" / "work")
        reads = [c[1] for c in fake.calls if c[0] == "read_om_tmp_surface"]
        self.assertEqual(reads, [work / "preassim_priorinf_mean_d02.nc",
                                 work / "preassim_mean_d02.nc"])
        with self.assertRaises(ValueError):
            pps.load_L(root, 3, self.mask, self.pre_q, pathway,
                       audit=FakeAudit(self.mask, self.L, self.pre_q,
                                       pre_shift=2e-6))
        bad_Ls = ([1.2, 1.0, 1.8, 2.0], [1.2, 0.9, 1.8, 2.0],
                  [1.2, np.nan, 1.8, 2.0], [1.2, np.inf, 1.8, 2.0])
        for bad in bad_Ls:
            with self.subTest(bad=bad):
                fake = FakeAudit(self.mask, np.asarray(bad, float), self.pre_q)
                with self.assertRaises(ValueError):
                    pps.load_L(root, 3, self.mask, self.pre_q, pathway, audit=fake)

    def test_rendering_smoke(self):
        mask = np.ones((10, 12), dtype=bool)
        mask[0, :] = False
        mask[:, -1] = False
        n = int(mask.sum())
        with tempfile.TemporaryDirectory() as td:
            root, pathway = Path(td) / "root", Path(td) / "pathway"
            out = Path(td) / "out"
            out.mkdir(parents=True)
            L_by_h = {}
            for h in pps.HOURS:
                rng = np.random.default_rng(100 + h)
                L = 1.05 + 1.5 * rng.random(n)
                L_by_h[h] = L
                skew = rng.normal(0.0, 0.8, n)
                std_shift = ((0.25 + 0.03 * h) * skew +
                             0.08 * rng.normal(size=n)) * (np.sqrt(L) - 1.0)
                pre_q = rng.normal(0.0, 0.01, n)
                np.savez(out / f"probit_skew_h{h:02d}.npz", valid_mask=mask,
                         skew=skew, std_shift=std_shift, pre_q=pre_q)

            def fake_loader(root_, h, valid_mask, pre_q_, pathway_):
                self.assertEqual(root_, root)
                self.assertEqual(pathway_, pathway)
                np.testing.assert_array_equal(valid_mask, mask)
                return L_by_h[h]

            with mock.patch.object(pps, "load_L", side_effect=fake_loader) as mocked:
                rc = pps.main(["--root", str(root), "--out", str(out),
                               "--pathway", str(pathway)])
            self.assertEqual(rc, 0)
            self.assertEqual(mocked.call_count, 3)
            png, pdf = out / "fig_probit_scaled.png", out / "fig_probit_scaled.pdf"
            csv_path = out / "scaling.csv"
            for path in (png, pdf, csv_path):
                self.assertTrue(path.is_file(), path.name)
                self.assertGreater(path.stat().st_size, 100)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            with csv_path.open(newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                self.assertEqual(reader.fieldnames, pps.CSV_FIELDS)
            self.assertEqual([int(r["cycle"]) for r in rows], list(pps.HOURS))
            for h, row in zip(pps.HOURS, rows):
                self.assertEqual(int(row["N"]), n)
                self.assertAlmostEqual(float(row["Lmin"]), float(L_by_h[h].min()))
                self.assertAlmostEqual(float(row["Lmax"]), float(L_by_h[h].max()))
                self.assertAlmostEqual(float(row["Lmean"]), float(L_by_h[h].mean()))
                for key in pps.CSV_FIELDS[2:]:
                    self.assertTrue(np.isfinite(float(row[key])), key)
                for key in pps.CSV_FIELDS[5:]:
                    self.assertGreaterEqual(float(row[key]), -1.0000001)
                    self.assertLessEqual(float(row[key]), 1.0000001)


if __name__ == "__main__":
    unittest.main()
