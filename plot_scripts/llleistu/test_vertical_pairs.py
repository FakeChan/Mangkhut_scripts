import tempfile, unittest, warnings
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
import matplotlib.image as mpimg
import plot_vertical_pairs as pvp

TIME = "2020-01-01T00:00:00"
LEADS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
HEIGHTS = (100.0, 600.0, 1200.0)
DEPTHS = (0.0, 25.0, 50.0)
COMBOS = (("SC", "EAKF"), ("WC", "EAKF"), ("SC", "QCF_RHF"), ("WC", "QCF_RHF"))
COFF = {("SC", "EAKF"): 0.0, ("WC", "EAKF"): 0.4, ("SC", "QCF_RHF"): 0.8, ("WC", "QCF_RHF"): 1.2}

def _ens(var, region, cycle, lead, level, cp, ft):
    base = {"T_phys": 280.0, "QVAPOR": 0.005, "OM_TMP": 285.0}[var] + 0.5 * lead + 2.0 * level
    base += (3.0 if region != pvp.REGION else 0.0) + (1.0 if cycle == 3 else 0.0)
    fac = 1e-6 if var == "QVAPOR" else 1.0
    if (cp, ft) == ("SC", "EAKF"): off = 3.0 + 0.20 * lead
    elif (cp, ft) == ("WC", "EAKF"): off = 1.0 + 0.05 * lead
    elif (cp, ft) == ("SC", "QCF_RHF"): off = 2.2 + 0.10 * level + 0.02 * lead
    else: off = 0.4 + 0.08 * level + 0.06 * lead
    return base + fac * off

def _rmse(lead, level, cp, ft):
    if (cp, ft) == ("SC", "EAKF"): return 1.0 + 0.10 * level + 0.05 * lead
    if (cp, ft) == ("WC", "EAKF"): return 2.0 + 0.12 * level + 0.02 * lead
    if (cp, ft) == ("SC", "QCF_RHF"): return 0.8 + 0.05 * level + 0.03 * lead
    return 1.6 + 0.04 * level + 0.01 * lead

def _pblh(cp, ft, lead):
    return {("SC", "EAKF"): 900.0, ("SC", "QCF_RHF"): 950.0,
            ("WC", "EAKF"): 800.0, ("WC", "QCF_RHF"): 850.0}[(cp, ft)] + 40.0 * lead

def _ml(cp, ft, lead):
    return {("SC", "EAKF"): 80.0, ("SC", "QCF_RHF"): 90.0,
            ("WC", "EAKF"): 50.0, ("WC", "QCF_RHF"): 60.0}[(cp, ft)] + 10.0 * lead

def make_iface(root):
    atm, ocean = [], []
    for region in (pvp.REGION, "other_region"):
        for cycle in (0, 3):
            for lead in LEADS:
                stage = "analysis" if lead == 0 else "forecast"
                for cp, ft in COMBOS:
                    for level in (0, 1, 2):
                        base = dict(time=TIME, cycle=cycle, lead=lead, stage=stage, region=region,
                                    coupling=cp, filter=ft, level=level, npoints=100 + level, n_members=32)
                        for var in ("T_phys", "QVAPOR"):
                            atm.append(base | dict(
                                variable=var, ens_mean=_ens(var, region, cycle, lead, level, cp, ft),
                                rmse=_rmse(lead, level, cp, ft), height_m=HEIGHTS[level] + COFF[(cp, ft)],
                                pblh_mean=9999.0 if lead == 0 else _pblh(cp, ft, lead)))
                        ocean.append(base | dict(
                            ens_mean=_ens("OM_TMP", region, cycle, lead, level, cp, ft),
                            rmse=_rmse(lead, level, cp, ft), depth_m=DEPTHS[level] + COFF[(cp, ft)],
                            om_ml_mean=9999.0 if lead == 0 else _ml(cp, ft, lead)))
    pd.DataFrame(atm).to_csv(root / "vertical_atm_profiles.csv", index=False)
    pd.DataFrame(ocean).to_csv(root / "vertical_ocean_profiles.csv", index=False)

class TestVerticalPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.iface = cls.root / "interface"; cls.iface.mkdir(); cls.out = cls.root / "out"
        make_iface(cls.iface)
        cls.atm = pvp._load(cls.iface / "vertical_atm_profiles.csv", "atm")
        cls.ocean = pvp._load(cls.iface / "vertical_ocean_profiles.csv", "ocean")
        cls.pairs = pvp.build(cls.iface, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _row(self, var, lead=1.0, level=1, region=pvp.REGION, cycle=0):
        d = self.pairs[(self.pairs["region"] == region) & (self.pairs["cycle"] == cycle) &
                       (self.pairs["variable"] == var) & (self.pairs["lead"] == lead) &
                       (self.pairs["level"] == level)]
        self.assertEqual(len(d), 1)
        return d.iloc[0]

    def test_calculations_and_export(self):
        r = self._row("T_phys")
        expected = dict(height_m=600.6, npoints=101, n_members=32, pblh_mean=915.0,
                        sc_pblh_mean=965.0, sc_pblh_mean_eakf=940.0, sc_pblh_mean_qcf_rhf=990.0,
                        response_eakf=2.15, response_qcf_rhf=1.78,
                        response_qcf_minus_eakf=-0.37, rmse_gain_eakf=0.99,
                        rmse_gain_qcf_rhf=0.77, rmse_gain_qcf_minus_eakf=-0.22,
                        rmse_eakf_minus_qcf_rhf_sc=0.27, rmse_eakf_minus_qcf_rhf_wc=0.49)
        for key, val in expected.items():
            self.assertAlmostEqual(r[key], val, places=9, msg=key)
        q = self._row("QVAPOR")
        self.assertAlmostEqual(q["response_eakf"], 2.15e-6, places=12)
        self.assertAlmostEqual(q["rmse_gain_qcf_minus_eakf"], -0.22, places=9)
        o = self._row("OM_TMP")
        self.assertAlmostEqual(o["depth_m"], 25.6, places=9)
        self.assertAlmostEqual(o["response_eakf"], 2.15, places=9)
        self.assertAlmostEqual(o["sc_om_ml_mean"], 95.0, places=9)
        self.assertAlmostEqual(o["om_ml_mean"], 80.0, places=9)
        self.assertAlmostEqual(o["sc_om_ml_mean_eakf"], 90.0, places=9)
        self.assertAlmostEqual(o["sc_om_ml_mean_qcf_rhf"], 100.0, places=9)
        csv = pd.read_csv(self.out / "vertical_pairs.csv")
        self.assertEqual(list(csv.columns), pvp.OUTCOLS)
        self.assertEqual(len(csv), len(self.pairs))
        self.assertEqual(set(csv["region"]), {pvp.REGION, "other_region"})
        self.assertEqual(set(csv["cycle"]), {0, 3})
        self.assertEqual(set(csv["variable"]), set(pvp.VAR_ORDER))

    def test_stale_stage(self):
        self.assertEqual(len(self.atm[self.atm["lead"] == 0]), 0)
        o0 = self.ocean[self.ocean["lead"] == 0]
        self.assertGreater(len(o0), 0)
        self.assertTrue(o0["om_ml_mean"].isna().all())
        self.assertTrue(self.ocean.loc[self.ocean["lead"] > 0, "om_ml_mean"].notna().all())
        p0 = self.pairs[(self.pairs["variable"] == "OM_TMP") & (self.pairs["lead"] == 0)]
        self.assertGreater(len(p0), 0)
        self.assertTrue(p0["om_ml_mean"].isna().all())
        self.assertTrue(p0["sc_om_ml_mean"].isna().all())
        self.assertTrue(p0["sc_om_ml_mean_eakf"].isna().all())
        self.assertTrue(p0["sc_om_ml_mean_qcf_rhf"].isna().all())
        self.assertTrue(self.pairs.loc[self.pairs["variable"] != "OM_TMP", "lead"].gt(0).all())
        raw = pd.read_csv(self.iface / "vertical_atm_profiles.csv")
        bad = raw.copy()
        idx = bad.index[(bad["lead"] == 0.5) & (bad["cycle"] == 0) & (bad["region"] == pvp.REGION)][0]
        bad.loc[idx, "stage"] = "analysis"
        path = self.root / "bad_stage_atm.csv"; bad.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "stage/lead mismatch"): pvp._load(path, "atm")
        bad0 = raw.copy(); bad0.loc[bad0.index[bad0["lead"] == 0][0], "stage"] = "forecast"
        path0 = self.root / "bad_stage0_atm.csv"; bad0.to_csv(path0, index=False)
        with self.assertRaisesRegex(ValueError, "stage/lead mismatch"): pvp._load(path0, "atm")

    def test_support_mismatch_and_duplicates(self):
        key = ((self.atm["region"] == pvp.REGION) & (self.atm["cycle"] == 0) &
               (self.atm["lead"] == 1.0) & (self.atm["level"] == 1) &
               (self.atm["variable"] == "T_phys"))
        idx = self.atm.index[key & (self.atm["coupling"] == "WC") & (self.atm["filter"] == "QCF_RHF")][0]
        with self.assertRaisesRegex(ValueError, "support combination/count mismatch"):
            pvp._pair(self.atm.drop(idx), self.ocean)
        dup = pd.concat([self.atm, self.atm.loc[[idx]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pvp._pair(dup, self.ocean)
        sup = self.atm.copy(); sup.loc[idx, "npoints"] = 999
        with self.assertRaisesRegex(ValueError, "support count mismatch"):
            pvp._pair(sup, self.ocean)
        supn = self.atm.copy(); supn.loc[idx, "n_members"] = 64
        with self.assertRaisesRegex(ValueError, "support count mismatch"):
            pvp._pair(supn, self.ocean)

    def test_plot_outputs(self):
        for stem in ("fig10_paired_response", "fig10_paired_skill"):
            png = self.out / f"{stem}.png"; pdf = self.out / f"{stem}.pdf"
            self.assertTrue(png.is_file() and png.stat().st_size > 10000)
            self.assertTrue(pdf.is_file() and pdf.stat().st_size > 1000)
            self.assertEqual(mpimg.imread(png).shape[:2], (1760, 2200))
            with open(pdf, "rb") as f:
                self.assertTrue(f.read(5).startswith(b"%PDF"))
        selected = pvp.plot_figures(self.pairs, self.out)
        self.assertEqual(set(selected["region"]), {pvp.REGION})
        self.assertEqual(set(selected["cycle"]), {0})
        with self.assertRaisesRegex(ValueError, "No pairs"):
            pvp.plot_figures(self.pairs, self.out, region="missing")

    def test_filter_specific_sc_lines(self):
        captured = []; real_close = pvp.plt.close
        with mock.patch.object(pvp.plt, "close", side_effect=captured.append):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always"); pvp.plot_figures(self.pairs, self.out)
        try:
            self.assertEqual(len(captured), 2)
            self.assertFalse([str(w.message) for w in caught if "pcolormesh" in str(w.message)])
            leads = np.arange(0.5, 3.0 + 0.25, 0.5); aux_fn = {0: _pblh, 2: _ml}
            for fig in captured:
                line_axes = [ax for ax in fig.axes if ax.get_lines()]
                self.assertEqual(len(line_axes), 6)
                for row, fn in aux_fn.items():
                    for ci, ft in enumerate(("EAKF", "QCF_RHF")):
                        ln = line_axes[2 * row + ci].get_lines()[0]
                        np.testing.assert_allclose(ln.get_xdata(), leads)
                        np.testing.assert_allclose(ln.get_ydata(), [fn("SC", ft, l) for l in leads])
                self.assertFalse(np.allclose(line_axes[0].get_lines()[0].get_ydata(),
                                             line_axes[1].get_lines()[0].get_ydata()))
                self.assertFalse(np.allclose(line_axes[4].get_lines()[0].get_ydata(),
                                             line_axes[5].get_lines()[0].get_ydata()))
            fig = captured[0]
            self.assertEqual(len(fig.axes), 15)
            for i in (0, 1, 2, 5, 6, 7, 10, 11, 12):
                ax = fig.axes[i]
                self.assertAlmostEqual(ax.get_xlim()[0], -0.25); self.assertAlmostEqual(ax.get_xlim()[1], 3.25)
                np.testing.assert_allclose(ax.get_xticks(), pvp.TIME_CENTERS)
        finally:
            for fig in captured: real_close(fig)

if __name__ == "__main__":
    unittest.main()
