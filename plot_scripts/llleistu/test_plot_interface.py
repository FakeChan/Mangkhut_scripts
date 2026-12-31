"""Tests for plot_interface.py using synthetic CSV fixtures."""
from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_interface as pi

BASE_TIME = pd.Timestamp("2018-09-10 00:00:00")


def _wrf_time(hour: float) -> str:
    return (BASE_TIME + pd.Timedelta(hours=float(hour))).strftime(
        "%Y-%m-%d_%H:%M:%S")


def _bias_table() -> pd.DataFrame:
    rows = []
    leads = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    for cycle in (0, 3, 6):
        for lead in leads:
            for coupling in ("WC", "SC"):
                for filt in ("EAKF", "QCF_RHF"):
                    bias = (0.18 if coupling == "WC" else 0.10)
                    bias += (0.04 if filt == "QCF_RHF" else 0.0) * lead
                    bias += 0.03 * np.sin(lead + cycle)
                    std = 1.05 + 0.08 * lead + (0.12 if coupling == "WC" else 0.0)
                    std -= 0.05 * (filt == "QCF_RHF")
                    bias_sq, std_sq = bias ** 2, std ** 2
                    mse = bias_sq + std_sq
                    rows.append(dict(
                        time=_wrf_time(cycle + lead), cycle=cycle, lead=lead,
                        stage="analysis" if lead == 0.0 else "forecast",
                        region="all_0_150",
                        coupling=coupling, filter=filt, variable="OM_TMP",
                        npoints=100, n_members=6,
                        ens_mean=300.0 + bias, nr_mean=300.0,
                        bias=bias, std=std, rmse=np.sqrt(mse),
                        bias_sq=bias_sq, std_sq=std_sq, mse=mse))
    return pd.DataFrame(rows)


def _flux_table() -> pd.DataFrame:
    rows = []
    regions = [r for r, _ in pi.FIG9_REGIONS]
    contrasts = ("ERR_SC_EAKF", "ERR_SC_QCF",
                 "QCF_minus_EAKF_SC", "SC_minus_WC_QCF")
    for region in regions:
        for flux_var in ("HFX", "LH"):
            for cycle in (0, 3, 6):
                for lead in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    hour = cycle + lead
                    for contrast in contrasts:
                        dyn_rms = 8.0 + 0.4 * hour + 0.2 * np.cos(hour)
                        thermo_rms = 4.0 + 0.2 * hour + 0.1 * np.sin(hour)
                        dyn_mse, thermo_mse = dyn_rms ** 2, thermo_rms ** 2
                        if contrast == "SC_minus_WC_QCF":
                            thermo_rms = 3.0 + 0.25 * hour
                            dyn_rms = 7.0 + 0.35 * hour
                            dyn_mse, thermo_mse = dyn_rms ** 2, thermo_rms ** 2
                        dyn_diff = -2.0 - 0.2 * np.sin(hour)
                        thermo_diff = -1.0 + 0.1 * np.cos(hour)
                        cross_diff = 0.2
                        proxy_diff = dyn_diff + thermo_diff + cross_diff
                        actual = 18.0 + 0.5 * hour
                        if contrast == "ERR_SC_EAKF":
                            actual += 0.8
                        rows.append(dict(
                            time=_wrf_time(hour), cycle=cycle, lead=lead,
                            region=region,
                            flux_var=flux_var, contrast=contrast,
                            npoints=80, n_members=6, alpha=0.8,
                            proxy_corr=0.82 + 0.02 * np.sin(hour),
                            actual_rmse=actual, actual_rmse_diff=-0.7,
                            proxy_rmse=actual + 0.1, proxy_mse_diff=proxy_diff,
                            thermo_mean=1.0, dyn_mean=2.0,
                            thermo_rms=thermo_rms, dyn_rms=dyn_rms,
                            thermo_mse=thermo_mse, dyn_mse=dyn_mse,
                            cross_mse=0.3, thermo_mse_diff=thermo_diff,
                            dyn_mse_diff=dyn_diff, cross_mse_diff=cross_diff,
                            u10_rmse=3.0, u10_bias=0.1,
                            dX_rmse=0.4, dX_bias=0.02))
    return pd.DataFrame(rows)


def _atm_table() -> pd.DataFrame:
    rows = []
    heights = (13.0, 100.0, 300.0, 600.0, 1000.0, 1500.0, 2100.0)
    for cycle in (0, 3, 6):
        for lead in (0.0, 1.0, 2.0, 3.0):
            for coupling in ("WC", "SC"):
                for filt in ("EAKF", "QCF_RHF"):
                    pblh = 750.0 + 80.0 * lead + (60.0 if coupling == "SC" else 0.0)
                    for level, height in enumerate(heights):
                        height_m = height + 0.04 * np.sin(
                            2.0 * cycle + 1.3 * lead + 0.7 * level)
                        height_km = height_m / 1000.0
                        ens = 290.0 + 0.7 * height_km + (1.0 if coupling == "SC" else 0.0)
                        ens += 0.2 * np.sin(lead + height_km) + 0.05 * cycle
                        nr = 290.0 + 0.7 * height_km + 0.1 * np.cos(lead + height_km)
                        bias = ens - nr
                        std = 0.8 + 0.1 * height_km
                        rmse = 1.3 + 0.1 * height_km + 0.1 * lead
                        rmse += 0.35 if coupling == "WC" else 0.0
                        rmse += 0.15 if filt == "EAKF" else 0.0
                        rows.append(dict(
                            time=_wrf_time(cycle + lead), cycle=cycle, lead=lead,
                            stage="analysis" if lead == 0.0 else "forecast",
                            region="coldwake_40_150_east",
                            coupling=coupling, filter=filt, variable="T_phys",
                            level=level, height_m=height_m, npoints=60, n_members=6,
                            ens_mean=ens, nr_mean=nr, bias=bias, std=std, rmse=rmse,
                            pblh_mean=pblh, nr_pblh_mean=pblh - 50.0))
    return pd.DataFrame(rows)


def _ocean_table() -> pd.DataFrame:
    rows = []
    depths = (5.0, 20.0, 40.0, 60.0)
    for cycle in (0, 3, 6):
        for lead in (0.0, 1.0, 2.0, 3.0):
            for coupling in ("WC", "SC"):
                for filt in ("EAKF", "QCF_RHF"):
                    ml = 25.0 - 2.0 * lead + (1.5 if coupling == "SC" else 0.0)
                    for level, depth in enumerate(depths):
                        ens = 301.0 - 0.08 * depth + (0.4 if coupling == "SC" else 0.0)
                        ens += 0.15 * np.cos(lead + depth / 20.0)
                        nr = 301.0 - 0.08 * depth + 0.05 * lead
                        bias = ens - nr
                        std = 0.35 + 0.002 * depth
                        rmse = 0.75 + 0.002 * depth + 0.04 * lead
                        rmse += 0.12 if coupling == "WC" else 0.0
                        rmse += 0.08 if filt == "EAKF" else 0.0
                        rows.append(dict(
                            time=_wrf_time(cycle + lead), cycle=cycle, lead=lead,
                            stage="analysis" if lead == 0.0 else "forecast",
                            region="coldwake_40_150_east",
                            coupling=coupling, filter=filt, level=level,
                            depth_m=depth, npoints=50, n_members=6,
                            ens_mean=ens, nr_mean=nr, bias=bias, std=std, rmse=rmse,
                            om_ml_mean=ml, nr_om_ml_mean=ml + 1.0))
    return pd.DataFrame(rows)


def _write_fixture(root: Path) -> None:
    _bias_table().to_csv(root / "bias_std_timeseries.csv", index=False)
    _flux_table().to_csv(root / "flux_decomp_timeseries.csv", index=False)
    _atm_table().to_csv(root / "vertical_atm_profiles.csv", index=False)
    _ocean_table().to_csv(root / "vertical_ocean_profiles.csv", index=False)


class PlotInterfaceTests(unittest.TestCase):
    def test_cli_generates_all_figures_without_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            audit = pd.DataFrame([
                dict(cycle=0, region="0-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.6, mean_mse_gain_total=1.0),
                dict(cycle=0, region="0-150km", filter="EAKF",
                     mean_mse_gain_raw_to_pre=0.45, mean_mse_gain_total=0.8),
                dict(cycle=3, region="0-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.1, mean_mse_gain_total=1.0),
                dict(cycle=0, region="40-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.2, mean_mse_gain_total=1.0),
            ])
            audit.to_csv(root / "fig6_stage_audit.csv", index=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rc = pi.main(["--out-dir", str(root), "--pathway-dir", str(root)])
            self.assertEqual(rc, 0)
            self.assertEqual([], [f"{w.category.__name__}: {w.message}"
                                  for w in caught])
            for stem in ("fig8_bias_std", "fig9_flux_decomp",
                         "fig10_vertical_propagation"):
                png = root / f"{stem}.png"
                pdf = root / f"{stem}.pdf"
                self.assertTrue(png.is_file(), png)
                self.assertTrue(pdf.is_file(), pdf)
                self.assertGreater(png.stat().st_size, 1000)
                self.assertGreater(pdf.stat().st_size, 1000)
                self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(pdf.read_bytes()[:4], b"%PDF")

    def test_probit_audit_filters_cycle_and_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fig6_stage_audit.csv"
            pd.DataFrame([
                dict(cycle=0, region="0-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.8, mean_mse_gain_total=1.0),
                dict(cycle=0, region="0-150km", filter="EAKF",
                     mean_mse_gain_raw_to_pre=0.6, mean_mse_gain_total=1.0),
                dict(cycle=3, region="0-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.1, mean_mse_gain_total=1.0),
                dict(cycle=0, region="40-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.2, mean_mse_gain_total=1.0),
            ]).to_csv(path, index=False)
            audit = pi._load_probit_audit(path)
        self.assertAlmostEqual(audit["QCF_RHF"], 80.0)
        self.assertAlmostEqual(audit["EAKF"], 60.0)
        self.assertNotIn("gap_share", audit)
        self.assertEqual(pi._load_probit_audit(Path(tmp) / "missing.csv"), {})

    def test_probit_audit_gap_share(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fig6_stage_audit.csv"
            pd.DataFrame([
                dict(cycle=0, region="0-150km", filter="QCF_RHF",
                     mean_mse_gain_raw_to_pre=0.6, mean_mse_gain_total=1.0),
                dict(cycle=0, region="0-150km", filter="EAKF",
                     mean_mse_gain_raw_to_pre=0.45, mean_mse_gain_total=0.8),
            ]).to_csv(path, index=False)
            audit = pi._load_probit_audit(path)
        self.assertAlmostEqual(audit["QCF_RHF"], 60.0)
        self.assertAlmostEqual(audit["EAKF"], 56.25)
        self.assertAlmostEqual(audit["gap_share"], 75.0)

    def test_prefer_forecast_keeps_analysis_at_zero_lead(self):
        df = pi._coerce_numeric(_bias_table())
        out = pi._prefer_forecast(df)
        zero = out[np.isclose(out["lead"], 0.0)]
        self.assertFalse(zero.empty)
        self.assertTrue(zero["stage"].eq("analysis").all())
        self.assertTrue(out.loc[out["lead"] > 0.0, "stage"].eq("forecast").all())
        self.assertEqual(sorted(out["lead"].unique().tolist()),
                         [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        dup = pd.concat([zero, zero.assign(stage="forecast")], ignore_index=True)
        deduped = pi._prefer_forecast(dup)
        self.assertTrue(deduped["stage"].eq("analysis").all())
        self.assertEqual(len(deduped), len(zero))

    def test_fig9_uses_numeric_hour_utc(self):
        raw = _flux_table()
        coerced = pi._coerce_numeric(raw)
        self.assertTrue(coerced["time"].map(lambda v: isinstance(v, str)).all())
        with tempfile.TemporaryDirectory() as tmp:
            orig_save = pi._save
            pi._save = lambda fig, out_dir, stem: None
            try:
                pi.plot_fig9(raw, Path(tmp))
                lines = plt.gcf().axes[0].lines
                self.assertTrue(lines)
                x = np.asarray(lines[0].get_xdata(), dtype=float)
                self.assertTrue(np.all(np.isfinite(x)))
                self.assertTrue(np.allclose(x, np.arange(0.5, 9.5, 0.5)))
            finally:
                pi._save = orig_save
                plt.close("all")

    def test_fig10_pivot_is_dense_with_jittered_heights(self):
        df = pi._prefer_forecast(pi._coerce_numeric(_atm_table()))
        df = df[df["region"].eq(pi.REGION_COLDWAKE)
                & df["variable"].eq("T_phys")
                & df["lead"].between(0.0, 3.0)].copy()
        df["height_km"] = df["height_m"] / 1000.0
        self.assertGreater(df.groupby("level")["height_m"].nunique().max(), 1)
        level_y = pi._level_coords(df, "height_km")
        fields = []
        for coupling, filt, cycle in (("SC", "QCF_RHF", 0), ("WC", "QCF_RHF", 0),
                                      ("SC", "EAKF", None)):
            field = pi._profile_pivot(df, coupling, filt, "rmse", cycle=cycle)
            self.assertIsNotNone(field)
            mat, leads, levels = field
            self.assertEqual(levels.tolist(), list(range(7)))
            self.assertEqual(leads.tolist(), [0.0, 1.0, 2.0, 3.0])
            self.assertEqual(mat.shape, (7, 4))
            self.assertTrue(np.all(np.isfinite(mat.to_numpy(float))))
            arr, x, y = pi._with_level_coords(field, level_y)
            self.assertEqual(arr.shape, (7, 4))
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(np.all(np.diff(y) > 0.0))
            fields.append(field)
        diff = pi._difference(fields[0], fields[1], fields[0])
        self.assertEqual(diff[0].shape, (7, 4))
        self.assertTrue(np.all(np.isfinite(diff[0])))

    def test_constant_contour_is_skipped_without_warnings(self):
        fig, ax = plt.subplots()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                pi._contour_if_variable(
                    ax, np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0]),
                    np.ones((2, 3)))
        finally:
            plt.close(fig)

    def test_symmetric_scale_ignores_nonfinite_and_zero(self):
        self.assertEqual(pi._symmetric_max([None, np.array([np.nan, 0.0])]), 1.0)
        self.assertAlmostEqual(
            pi._symmetric_max([np.array([-2.0, np.nan]), np.array([3.0])]), 3.0)


if __name__ == "__main__":
    unittest.main()
