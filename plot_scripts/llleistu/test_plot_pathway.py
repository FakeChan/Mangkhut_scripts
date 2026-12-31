#!/usr/bin/env python3
"""Synthetic tests for plot_pathway.py (fig5-fig7 plot-only CLI)."""
from __future__ import annotations

import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_pathway as pp

SITE_XY = [(0.0, 0.0), (50.0, 0.0), (0.0, -80.0), (-100.0, 40.0),
           (30.0, 110.0), (-60.0, -120.0), (140.0, 20.0), (170.0, 0.0)]
USED_SETS = {"EAKF": {0, 1, 2, 3, 7}, "QCF_RHF": {1, 2, 4, 5, 7}}


def _disk(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.hypot(x, y) <= pp.RADIUS_KM + 1e-9


def expected_fig6_fields(out_dir: Path, cycle: int):
    data = pp.load_fig6(out_dir / f"fig6_{cycle:02d}.npz")
    valid = np.isfinite(data["nr"])

    def masked(arr):
        return np.where(valid & np.isfinite(arr), arr, np.nan)

    g0 = masked(data["gain"][0])
    g1 = masked(data["gain"][1])
    inc0 = masked(data["increment"][0])
    inc1 = masked(data["increment"][1])
    return {
        "gain": (g0, g1, g1 - g0),
        "increment": (inc0, inc1, inc1 - inc0),
    }


def create_synthetic_dataset(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ci, cycle in enumerate(pp.CYCLES):
        for filt in pp.FILTERS:
            for si, (x, y) in enumerate(SITE_XY):
                base = 0.45 + 0.06 * ci + 0.025 * si
                corr = base if filt == "EAKF" else base + 0.04 - 0.018 * (si % 4)
                rows.append({
                    "cycle": cycle, "filter": filt, "raw_id": f"S{si + 1:02d}",
                    "x": x, "y": y, "radius": float(np.hypot(x, y)),
                    "corr": float(corr), "kept": 1, "qc": si % 2,
                    "used": int(si in USED_SETS[filt]),
                    "cov": 20.0 + si + ci, "innovation": -0.1 + 0.02 * si + 0.01 * ci,
                })
    pd.DataFrame(rows).to_csv(out_dir / "fig5_sites.csv", index=False)

    axis = np.linspace(-150.0, 150.0, 31)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    disk = _disk(x, y)
    land = disk & (x > 50.0) & (x < 110.0) & (y > 50.0) & (y < 110.0)
    valid = disk & ~land
    for ci, cycle in enumerate(pp.CYCLES):
        phase = 0.3 * ci
        err = (1.5 * np.cos(np.deg2rad(2.5 * x) + phase)
               + 0.4 * np.sin(np.deg2rad(2.0 * y)) + 0.1 * ci)
        inc_e = (-0.45 * np.cos(np.deg2rad(2.5 * x) + phase)
                 - 0.12 * np.sin(np.deg2rad(2.0 * y)) + 0.02 * ci)
        inc_q = (-0.30 * np.cos(np.deg2rad(2.5 * x) + phase)
                 - 0.30 * np.sin(np.deg2rad(2.0 * y)) - 0.03 * ci)
        nr = 290.0 + 0.05 * x - 0.03 * y
        prior = nr + err
        analysis_e = prior + inc_e
        analysis_q = prior + inc_q
        gain_e = (prior - nr) ** 2 - (analysis_e - nr) ** 2
        gain_q = (prior - nr) ** 2 - (analysis_q - nr) ** 2

        def mask_nan(arr):
            return np.where(valid, arr, np.nan)

        def stack(a, b):
            return np.stack([mask_nan(a), mask_nan(b)])

        np.savez(
            out_dir / f"fig6_{cycle:02d}.npz",
            x=x, y=y, nr=mask_nan(nr), prior=stack(prior, prior),
            analysis=stack(analysis_e, analysis_q),
            increment=stack(inc_e, inc_q), gain=stack(gain_e, gain_q),
        )

    base = {"OM_TMP": 0.8, "TSK": 1.3, "HFX": 60.0, "T2": 2.1}
    series_rows = []
    for ci, cycle in enumerate(pp.CYCLES):
        for var in pp.VARIABLES:
            leads = pp.LEADS if var == pp.LEAD0_ONLY_VARIABLE else pp.LEADS[1:]
            for lead in leads:
                scale = base[var]
                for coupling in pp.COUPLINGS:
                    coup_fac = 1.0 if coupling == "WC" else 1.12
                    gap = scale * (0.06 + 0.01 * ci + 0.015 * lead) * (
                        1.25 if coupling == "WC" else 1.0)
                    trend = (scale * (1.0 + 0.09 * lead) * coup_fac
                             * (1.0 + 0.03 * ci)
                             + scale * 0.05 * np.sin(2.0 * lead + ci))
                    if var == "OM_TMP" and abs(lead) < 1e-12:
                        trend = scale * (0.78 + 0.02 * ci) * coup_fac
                    for filt in pp.FILTERS:
                        rmse = trend + (0.5 * gap if filt == "EAKF" else -0.5 * gap)
                        series_rows.append({
                            "cycle": cycle, "lead": float(lead),
                            "coupling": coupling, "filter": filt,
                            "variable": var, "rmse": float(rmse),
                            "npoints": 100 + ci, "n_members": 50,
                        })
    pd.DataFrame(series_rows).to_csv(out_dir / "fig7_series.csv", index=False)


def _rects_overlap(a, b, tol: float = 1e-9) -> bool:
    return not (a.x1 <= b.x0 + tol or a.x0 >= b.x1 - tol
                or a.y1 <= b.y0 + tol or a.y0 >= b.y1 - tol)


class PlotPathwayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.out_dir = cls.root / "data"
        create_synthetic_dataset(cls.out_dir)
        cls.captured = {}
        orig_save = pp.save_figure

        def spy_save(fig, out_dir_arg, stem):
            cls.captured[stem] = fig
            return orig_save(fig, out_dir_arg, stem)

        argv = ["plot_pathway.py", "--out-dir", str(cls.out_dir)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(pp, "save_figure", spy_save), \
                contextlib.redirect_stdout(io.StringIO()):
            pp.main()

        cls.sites = pp.load_sites(cls.out_dir / "fig5_sites.csv")
        cls.paired = pp.pair_sites(cls.sites, cls.out_dir / "fig5_sites.csv")
        cls.fig6 = {c: pp.load_fig6(cls.out_dir / f"fig6_{c:02d}.npz")
                    for c in pp.CYCLES}
        cls.series = pp.load_series(cls.out_dir / "fig7_series.csv")
        cls.fields = {c: expected_fig6_fields(cls.out_dir, c) for c in pp.CYCLES}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ---- helpers ----
    def assert_colorbars_below(self, fig, n_main: int):
        main = fig.axes[:n_main]
        cbars = fig.axes[n_main:]
        self.assertGreater(len(cbars), 0)
        for cax in cbars:
            p = cax.get_position()
            self.assertGreaterEqual(p.x0, -1e-9)
            self.assertLessEqual(p.x1, 1.0 + 1e-9)
            self.assertGreaterEqual(p.y0, 0.0)
            self.assertLessEqual(p.y1, 1.0 + 1e-9)
            owners = [ax for ax in main
                      if (p.x0 >= ax.get_position().x0 - 1e-6
                          and p.x1 <= ax.get_position().x1 + 1e-6
                          and ax.get_position().y0 >= p.y1 - 1e-9)]
            self.assertGreater(len(owners), 0)
            owner = min(owners, key=lambda ax: ax.get_position().y0)
            self.assertLessEqual(p.y1, owner.get_position().y0 + 1e-9)
            self.assertLessEqual(owner.get_position().y0 - p.y1, 0.05)
            for ax in main:
                self.assertFalse(
                    _rects_overlap(p, ax.get_position()),
                    msg=f"colorbar overlaps panel {ax.get_title()!r}",
                )

    @staticmethod
    def _panel_letters(axes):
        letters = []
        for ax in axes:
            letters.extend(t.get_text()[1:-1] for t in ax.texts
                           if t.get_text().startswith("(")
                           and t.get_text().endswith(")")
                           and len(t.get_text()) == 3)
        return letters

    @staticmethod
    def _rotated_row_labels(fig):
        return [t.get_text() for t in fig.texts if abs(t.get_rotation() - 90) < 1e-6]

    @staticmethod
    def _scatter_array(collection):
        arr = collection.get_array()
        return np.ma.masked_invalid(np.asarray(arr, dtype=float)).filled(np.nan)

    @staticmethod
    def _mesh_grid(mesh, shape):
        arr = mesh.get_array()
        if np.ma.isMaskedArray(arr):
            arr = arr.filled(np.nan)
        return np.asarray(arr, dtype=float).reshape(shape)

    @staticmethod
    def _render_at_300dpi(fig):
        fig.set_dpi(300)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        return fig.canvas.get_renderer()

    @staticmethod
    def _axis_boxes(ax, renderer):
        boxes = [ax.get_window_extent(renderer)]
        for tick in ax.get_xticklabels():
            if tick.get_visible() and tick.get_text():
                boxes.append(tick.get_window_extent(renderer))
        for tick in ax.get_yticklabels():
            if tick.get_visible() and tick.get_text():
                boxes.append(tick.get_window_extent(renderer))
        if ax.get_xlabel():
            boxes.append(ax.xaxis.label.get_window_extent(renderer))
        if ax.get_ylabel():
            boxes.append(ax.yaxis.label.get_window_extent(renderer))
        return [b for b in boxes if b.width > 0 and b.height > 0]

    @staticmethod
    def _display_overlaps(a, b, tol: float = 0.5) -> bool:
        return not (a.x1 <= b.x0 + tol or a.x0 >= b.x1 - tol
                    or a.y1 <= b.y0 + tol or a.y0 >= b.y1 - tol)

    def assert_layout_clear_at_300dpi(self, fig, n_main: int):
        renderer = self._render_at_300dpi(fig)
        main = fig.axes[:n_main]
        cbars = fig.axes[n_main:]
        main_boxes = [(i, b) for i, ax in enumerate(main)
                      for b in self._axis_boxes(ax, renderer)]
        for j, cax in enumerate(cbars):
            for cb in self._axis_boxes(cax, renderer):
                for i, mb in main_boxes:
                    self.assertFalse(
                        self._display_overlaps(cb, mb),
                        msg=f"colorbar {j} overlaps panel {i} ticks/labels")
        for tx in fig.texts:
            tb = tx.get_window_extent(renderer)
            for j, cax in enumerate(cbars):
                for cb in self._axis_boxes(cax, renderer):
                    self.assertFalse(
                        self._display_overlaps(tb, cb),
                        msg=f"figure text {tx.get_text()!r} overlaps "
                            f"colorbar {j}")
            for i, mb in main_boxes:
                self.assertFalse(
                    self._display_overlaps(tb, mb),
                    msg=f"figure text {tx.get_text()!r} overlaps panel {i} "
                        f"ticks/labels")
        for i, tx in enumerate(fig.texts):
            tb = tx.get_window_extent(renderer)
            for other in fig.texts[i + 1:]:
                self.assertFalse(
                    self._display_overlaps(tb,
                                           other.get_window_extent(renderer)),
                    msg=f"figure text {tx.get_text()!r} overlaps "
                        f"{other.get_text()!r}")
        for leg in fig.legends:
            lb = leg.get_window_extent(renderer)
            for tx in fig.texts:
                self.assertFalse(
                    self._display_overlaps(lb, tx.get_window_extent(renderer)),
                    msg=f"legend overlaps figure text {tx.get_text()!r}")
            for i, mb in main_boxes:
                self.assertFalse(
                    self._display_overlaps(lb, mb),
                    msg=f"legend overlaps panel {i} ticks/labels")

    # ---- contract / helpers ----
    def test_helpers_and_contract(self):
        self.assertEqual(pp.CYCLES, (0, 3, 6))
        self.assertEqual(pp.FILTERS, ("EAKF", "QCF_RHF"))
        self.assertEqual(pp.VARIABLES, ("OM_TMP", "TSK", "HFX", "T2"))
        self.assertEqual(pp.LEADS, (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0))
        self.assertEqual(pp.EXP_COLORS["6mem_oceanAssim0Run1"], "#D55E00")
        self.assertEqual(pp.EXP_COLORS["6mem_oceanAssim1Run1"], "#009E73")
        self.assertEqual(pp.FILTER_LINESTYLES["EAKF"], "-")
        self.assertEqual(pp.FILTER_LINESTYLES["QCF_RHF"], (0, (5, 2)))
        self.assertEqual(pp.FILTER_MARKERS, {"EAKF": "o", "QCF_RHF": "s"})
        self.assertEqual(pp.format_colorbar_tick(0.0), "0")
        self.assertNotEqual(pp.format_colorbar_tick(-0.02), "")
        ticks = pp.symmetric_ticks(0.1)
        self.assertIn(0.0, ticks)
        self.assertTrue(all(-0.1 - 1e-9 <= t <= 0.1 + 1e-9 for t in ticks))
        self.assertAlmostEqual(pp.robust_symmetric_limit([-2.0, 1.0], 100.0), 2.0)
        self.assertAlmostEqual(pp.robust_symmetric_limit([-2.0, 1.0]), 1.98)
        self.assertAlmostEqual(pp.robust_symmetric_limit([np.nan, 2.0]), 2.0)
        self.assertEqual(pp.robust_symmetric_limit([np.nan]), 1.0)
        self.assertEqual(pp.robust_symmetric_limit(np.zeros(4)), 1.0)
        self.assertEqual(pp.symmetric_axis_ticks(160.0)[-1], 150.0)
        self.assertIn(0.0, pp.symmetric_axis_ticks(600.0))

        x = np.array([0.0, 170.0, 140.0])
        y = np.array([0.0, 0.0, 20.0])
        self.assertEqual(list(_disk(x, y)), [True, False, True])
        xs, ys = pp.used_site_xy(self.paired, 0, "EAKF")
        self.assertEqual(len(xs), 4)  # S08 (outside disk) excluded
        self.assertTrue(np.all(_disk(xs, ys)))
        xs, ys = pp.used_site_xy(self.paired, 0, "common")
        self.assertEqual(len(xs), 2)
        label = pp.mean_gain_label(np.array([1.0, 3.0, np.nan]))
        self.assertIn("Mean G = 2 K$^2$", label)
        self.assertIn("Mean ΔG", pp.mean_gain_label(np.array([-1.0, 1.0]), diff=True))
        masked = pp._masked_field(
            {"nr": np.array([[1.0, 1.0], [np.nan, 1.0]])},
            np.array([[1.0, np.nan], [5.0, 3.0]]))
        self.assertEqual(float(masked[1, 1]), 3.0)
        self.assertTrue(np.isnan(masked[0, 1]))
        self.assertTrue(np.isnan(masked[1, 0]))

        self.assertEqual(len(self.paired), 3 * len(SITE_XY))
        expected_diff = (self.paired["corr_qcf"] - self.paired["corr_eakf"])
        self.assertTrue(np.allclose(self.paired["corr_diff"], expected_diff))
        self.assertFalse(_disk(self.sites["x"].to_numpy(),
                               self.sites["y"].to_numpy())[-1])

    # ---- fig5 ----
    def test_fig5_correlation(self):
        fig = self.captured["fig5_correlation"]
        self.assertEqual(len(fig.axes), 18)
        main = fig.axes[:9]
        cbars = fig.axes[9:]
        self.assertEqual(self._panel_letters(main), list("abcdefghi"))
        self.assertEqual([ax.get_title() for ax in main[:3]],
                         ["00 UTC", "03 UTC", "06 UTC"])
        self.assertEqual(self._rotated_row_labels(fig),
                         ["EAKF", "QCF_RHF", "QCF_RHF − EAKF"])
        title = fig._suptitle.get_text()
        for token in ("d01", "OM_TMP", "LACC Ch4"):
            self.assertIn(token, title)
        self.assertNotIn("d02", title)
        legend_labels = [t.get_text() for t in fig.legends[0].get_texts()]
        self.assertEqual(legend_labels, [
            "Paired clear-sky site",
            "Used after DART QC (outlined; both filters for Δr)",
            "150 km radius", "Storm center",
        ])
        self.assert_colorbars_below(fig, 9)

        corr_limit = pp.robust_symmetric_limit(
            pp.finite_values(self.paired["corr_eakf"], self.paired["corr_qcf"]), 100.0)
        diff_limit = pp.robust_symmetric_limit(
            pp.finite_values(self.paired["corr_diff"]), 100.0)
        self.assertNotAlmostEqual(corr_limit, diff_limit)
        max_abs = float(np.max(np.abs(self.paired[["x", "y"]].to_numpy())))
        for row_idx in range(3):
            for col_idx, cycle in enumerate(pp.CYCLES):
                ax = main[row_idx * 3 + col_idx]
                sub = self.paired[self.paired["cycle"] == cycle]
                self.assertAlmostEqual(ax.get_aspect(), 1.0)
                self.assertGreaterEqual(ax.get_xlim()[1], max_abs)
                self.assertGreaterEqual(ax.get_ylim()[1], max_abs)
                self.assertGreaterEqual(ax.get_xlim()[1], 150.0)
                self.assertGreaterEqual(ax.get_ylim()[1], 150.0)
                self.assertEqual(ax.get_xlabel(), "")
                if col_idx == 0:
                    self.assertIn("y north", ax.get_ylabel())
                # circle + centre marker lines
                self.assertEqual(len(ax.lines), 2)
                circle = ax.lines[0]
                self.assertEqual(len(circle.get_xdata()), 361)
                self.assertAlmostEqual(float(np.max(circle.get_xdata())), 150.0)
                self.assertEqual(len(ax.lines[1].get_xdata()), 1)
                colls = ax.collections
                self.assertGreaterEqual(len(colls), 1)
                all_coll = colls[0]
                self.assertEqual(len(all_coll.get_offsets()), len(sub))
                values = self._scatter_array(all_coll)
                if row_idx == 0:
                    expected = sub["corr_eakf"].to_numpy(float)
                    used = sub["used_eakf"].to_numpy(int) == 1
                    lim = corr_limit
                elif row_idx == 1:
                    expected = sub["corr_qcf"].to_numpy(float)
                    used = sub["used_qcf"].to_numpy(int) == 1
                    lim = corr_limit
                else:
                    expected = sub["corr_diff"].to_numpy(float)
                    used = ((sub["used_eakf"].to_numpy(int) == 1)
                            & (sub["used_qcf"].to_numpy(int) == 1))
                    lim = diff_limit
                self.assertTrue(np.allclose(values, expected))
                self.assertAlmostEqual(all_coll.norm.vmin, -lim)
                self.assertAlmostEqual(all_coll.norm.vmax, lim)
                self.assertEqual(all_coll.cmap.name, "RdBu")
                edge = all_coll.get_edgecolors()
                self.assertEqual(edge.shape[-1], 4)
                self.assertTrue(np.all(edge[:, 3] > 0.0))
                self.assertTrue(np.all((edge[:, :3] > 0.3)
                                       & (edge[:, :3] < 0.95)))
                widths = np.asarray(all_coll.get_linewidths(), dtype=float)
                self.assertTrue(np.all((widths > 0.0) & (widths <= 0.6)))
                if used.any():
                    self.assertEqual(len(colls), 2)
                    self.assertEqual(len(colls[1].get_offsets()), int(used.sum()))
                else:
                    self.assertEqual(len(colls), 1)
                cax = cbars[row_idx * 3 + col_idx]
                tick_labels = [t.get_text() for t in cax.get_xticklabels()]
                self.assertIn("0", tick_labels)
                cbar_label = cax.get_xlabel()
                if row_idx == 2:
                    self.assertIn("QCF_RHF − EAKF", cbar_label)
                else:
                    self.assertIn("Pearson", cbar_label)
        footnote = next(t.get_text() for t in fig.texts
                        if "WRF domain" in t.get_text())
        self.assertIn("d01", footnote)
        self.assertNotIn("d02", footnote)
        self.assertIn("x east / y north of storm center (km)", footnote)
        self.assertIn("pale edge", footnote)
        self.assertFalse(any("Δr = 0" in t.get_text()
                             for ax in main for t in ax.texts))
        self.assert_layout_clear_at_300dpi(fig, 9)

    def test_fig5_identical_zero_diff(self):
        paired = self.paired.copy()
        zero_sub = paired["cycle"] == 0
        paired.loc[zero_sub, "corr_eakf"] = 0.0
        paired.loc[zero_sub, "corr_qcf"] = 0.0
        paired.loc[zero_sub, "corr_diff"] = 0.0
        captured = {}

        def fake_save(fig, out_dir_arg, stem):
            captured[stem] = fig
            return (Path(out_dir_arg) / f"{stem}.png",
                    Path(out_dir_arg) / f"{stem}.pdf")

        with mock.patch.object(pp, "save_figure", fake_save):
            pp.plot_fig5_correlation(paired, self.root / "identical")
        fig = captured["fig5_correlation"]
        main = fig.axes[:9]
        zero_ax = main[6]  # Δr row, 00 UTC column
        labels = [t.get_text() for t in zero_ax.texts
                  if "Δr" in t.get_text()]
        self.assertEqual(len(labels), 1)
        self.assertIn("00 UTC", labels[0])
        self.assertIn("Δr = 0", labels[0])
        coll = zero_ax.collections[0]
        self.assertTrue(np.all(np.asarray(coll.get_linewidths()) > 0.0))
        edge = coll.get_edgecolors()
        self.assertTrue(np.all(edge[:, 3] > 0.0))
        base_main = self.captured["fig5_correlation"].axes[:9]
        self.assertFalse(any("Δr = 0" in t.get_text()
                             for t in base_main[6].texts))
        pp.plt.close(fig)

    # ---- fig6 gain ----
    def test_fig6_gain(self):
        fig = self.captured["fig6_gain"]
        self.assertEqual(len(fig.axes), 18)
        main = fig.axes[:9]
        cbars = fig.axes[9:]
        self.assertEqual(self._panel_letters(main), list("abcdefghi"))
        self.assertEqual([ax.get_title() for ax in main[:3]],
                         ["EAKF", "QCF_RHF", "QCF_RHF − EAKF"])
        self.assertEqual(self._rotated_row_labels(fig),
                         ["00 UTC", "03 UTC", "06 UTC"])
        title = fig._suptitle.get_text()
        self.assertIn("d02", title)
        self.assertNotIn("d01", title)
        self.assertIn("150 km", title)
        footnote = next(t.get_text() for t in fig.texts
                        if "WRF domain" in t.get_text())
        self.assertIn("d02", footnote)
        self.assertNotIn("d01", footnote)
        self.assertIn("x east / y north of storm center (km)", footnote)
        self.assertIn("blue (positive) = gain improvement", footnote)
        self.assertEqual(len(fig.legends), 1)
        self.assert_colorbars_below(fig, 9)

        gain_limit = pp.robust_symmetric_limit(pp.finite_values(
            *(self.fields[c]["gain"][0] for c in pp.CYCLES),
            *(self.fields[c]["gain"][1] for c in pp.CYCLES)))
        diff_limit = pp.robust_symmetric_limit(pp.finite_values(
            *(self.fields[c]["gain"][2] for c in pp.CYCLES)))
        self.assertNotAlmostEqual(gain_limit, diff_limit)
        shape = self.fig6[0]["x"].shape
        for row_idx, cycle in enumerate(pp.CYCLES):
            data = self.fig6[cycle]
            for col_idx in range(3):
                ax = main[row_idx * 3 + col_idx]
                meshes = [c for c in ax.collections if hasattr(c, "get_array")]
                self.assertEqual(len(meshes), 1)
                mesh = meshes[0]
                self.assertTrue(mesh.get_rasterized())
                self.assertEqual(mesh.cmap.name, "RdBu")
                expected = self.fields[cycle]["gain"][col_idx]
                got = self._mesh_grid(mesh, shape)
                finite = np.isfinite(expected)
                self.assertTrue(np.array_equal(np.isfinite(got), finite))
                self.assertTrue(np.allclose(got[finite], expected[finite]))
                lim = diff_limit if col_idx == 2 else gain_limit
                self.assertAlmostEqual(mesh.norm.vmin, -lim)
                self.assertAlmostEqual(mesh.norm.vmax, lim)
                mean_text = [t.get_text() for t in ax.texts
                             if "Mean" in t.get_text() and "K$^2$" in t.get_text()]
                self.assertEqual(len(mean_text), 1)
                self.assertIn(f"{pp.native_mean(expected):.3g}", mean_text[0])
                prefix = "Mean ΔG" if col_idx == 2 else "Mean G"
                self.assertTrue(mean_text[0].startswith(prefix))
                mode = ("EAKF", "QCF_RHF", "common")[col_idx]
                xs, ys = pp.used_site_xy(self.paired, cycle, mode)
                self.assertEqual(ax.get_xlabel(), "")
                self.assertEqual(len(ax.lines), 2 + (1 if len(xs) else 0))
                if len(xs):
                    ring = ax.lines[2]
                    self.assertEqual(ring.get_marker(), "o")
                    self.assertTrue(np.allclose(ring.get_xdata(), xs))
                    self.assertTrue(np.allclose(ring.get_ydata(), ys))
                    self.assertIn(str(ring.get_markerfacecolor()).lower(), ("none", ""))
                self.assertGreaterEqual(ax.get_xlim()[1], 150.0)
                cax = cbars[row_idx * 3 + col_idx]
                tick_labels = [t.get_text() for t in cax.get_xticklabels()]
                self.assertIn("0", tick_labels)
                cbar_label = cax.get_xlabel()
                if col_idx == 2:
                    self.assertIn("difference", cbar_label)
                else:
                    self.assertIn("Gain G", cbar_label)
        # ring counts are inside disk only and common for difference
        for row_idx, cycle in enumerate(pp.CYCLES):
            counts = [len(pp.used_site_xy(self.paired, cycle, m)[0])
                      for m in ("EAKF", "QCF_RHF", "common")]
            expected_counts = [4, 4, 2]
            self.assertEqual(counts, expected_counts)
        self.assert_layout_clear_at_300dpi(fig, 9)

    # ---- fig6 00 detail ----
    def test_fig6_00_detail(self):
        fig = self.captured["fig6_00_detail"]
        self.assertEqual(len(fig.axes), 12)
        main = fig.axes[:6]
        cbars = fig.axes[6:]
        self.assertEqual(self._panel_letters(main), list("abcdef"))
        self.assertEqual([ax.get_title() for ax in main[:3]],
                         ["EAKF", "QCF_RHF", "QCF_RHF − EAKF"])
        self.assertEqual(self._rotated_row_labels(fig),
                         ["Analysis increment (K)", "Gain G (K$^2$)"])
        title = fig._suptitle.get_text()
        for token in ("00 UTC", "OM_TMP", "increment", "d02"):
            self.assertIn(token, title)
        self.assertNotIn("d01", title)
        footnote = next(t.get_text() for t in fig.texts
                        if "WRF domain" in t.get_text())
        self.assertIn("d02", footnote)
        self.assertNotIn("d01", footnote)
        self.assertIn("x east / y north of storm center (km)", footnote)
        self.assertIn("increment > 0 means warming", footnote)
        self.assertIn("blue = positive", footnote.lower())
        self.assertIn("improvement", footnote)
        cmap = pp.DIVERGING_CMAP
        self.assertGreater(cmap(1.0)[2], cmap(1.0)[0])  # positive -> blue
        self.assertGreater(cmap(0.0)[0], cmap(0.0)[2])  # negative -> red
        self.assert_colorbars_below(fig, 6)

        fields = self.fields[0]
        inc0, inc1, inc_diff = fields["increment"]
        g0, g1, g_diff = fields["gain"]
        limits = {
            "inc_base": pp.robust_symmetric_limit(pp.finite_values(inc0, inc1)),
            "inc_diff": pp.robust_symmetric_limit(pp.finite_values(inc_diff)),
            "gain_base": pp.robust_symmetric_limit(pp.finite_values(g0, g1)),
            "gain_diff": pp.robust_symmetric_limit(pp.finite_values(g_diff)),
        }
        self.assertNotAlmostEqual(limits["inc_base"], limits["inc_diff"])
        self.assertNotAlmostEqual(limits["gain_base"], limits["gain_diff"])
        shape = self.fig6[0]["x"].shape
        expected_rows = [
            (fields["increment"], "inc_base", "inc_diff", "Increment"),
            (fields["gain"], "gain_base", "gain_diff", "Gain"),
        ]
        for row_idx, (row_fields, base_key, diff_key, label_token) in enumerate(expected_rows):
            for col_idx in range(3):
                ax = main[row_idx * 3 + col_idx]
                meshes = [c for c in ax.collections if hasattr(c, "get_array")]
                self.assertEqual(len(meshes), 1)
                mesh = meshes[0]
                self.assertTrue(mesh.get_rasterized())
                self.assertEqual(mesh.cmap.name, "RdBu")
                expected = row_fields[col_idx]
                got = self._mesh_grid(mesh, shape)
                finite = np.isfinite(expected)
                self.assertTrue(np.array_equal(np.isfinite(got), finite))
                self.assertTrue(np.allclose(got[finite], expected[finite]))
                lim = limits[diff_key] if col_idx == 2 else limits[base_key]
                self.assertAlmostEqual(mesh.norm.vmin, -lim)
                self.assertAlmostEqual(mesh.norm.vmax, lim)
                self.assertEqual(ax.get_xlabel(), "")
                self.assertEqual(len(ax.lines), 2)  # circle + centre only
                cax = cbars[row_idx * 3 + col_idx]
                tick_labels = [t.get_text() for t in cax.get_xticklabels()]
                self.assertIn("0", tick_labels)
                cbar_label = cax.get_xlabel()
                self.assertIn(label_token.lower(), cbar_label.lower())
                self.assertIn("K", cbar_label)
                if row_idx == 1:
                    self.assertIn("K$^2$", cbar_label)
        self.assert_layout_clear_at_300dpi(fig, 6)

    def test_fig6_native_mask_projected_point_and_mean(self):
        xs = np.array([-100.0, 0.0, 150.1])
        ys = np.array([-100.0, 0.0, 100.0])
        y, x = np.meshgrid(ys, xs, indexing="ij")
        r = np.hypot(x, y)
        self.assertAlmostEqual(float(r[1, 2]), 150.1, places=6)
        self.assertGreater(float(r[1, 2]), pp.RADIUS_KM)
        nr = np.full((3, 3), 290.0)
        nr[0, 2] = np.nan   # projected outside and native invalid
        nr[2, 2] = np.nan
        nr[1, 0] = np.nan   # projected inside but native invalid
        g0 = np.full((3, 3), 1.0)
        g0[0, 2] = 100.0
        g0[1, 0] = 50.0
        g0[1, 2] = 10.0     # projected 150.1 km, valid native -> keep
        g0[2, 1] = np.nan   # native invalid field
        g1 = np.full((3, 3), 2.0)
        g1[0, 2] = 200.0
        g1[1, 0] = 60.0
        g1[1, 2] = 20.0
        g1[2, 1] = np.nan
        inc0 = np.full((3, 3), 0.5)
        inc0[0, 2] = 9.0
        inc0[1, 0] = 7.0
        inc0[1, 2] = 5.0
        inc0[2, 1] = np.nan
        inc1 = np.full((3, 3), 0.25)
        inc1[0, 2] = 8.0
        inc1[1, 0] = 6.0
        inc1[1, 2] = 4.0
        inc1[2, 1] = np.nan
        data = {
            "x": x, "y": y, "nr": nr,
            "prior": np.stack([nr, nr]),
            "analysis": np.stack([nr, nr]),
            "increment": np.stack([inc0, inc1]),
            "gain": np.stack([g0, g1]),
        }
        custom = {cycle: data for cycle in pp.CYCLES}
        captured = {}

        def fake_save(fig, out_dir_arg, stem):
            captured[stem] = fig
            return (Path(out_dir_arg) / f"{stem}.png",
                    Path(out_dir_arg) / f"{stem}.pdf")

        with mock.patch.object(pp, "save_figure", fake_save):
            pp.plot_fig6_gain(custom, self.paired, self.root / "native_point")
            pp.plot_fig6_00_detail(data, self.root / "native_point")
        valid = np.isfinite(nr)
        expected_field = np.where(valid & np.isfinite(g0), g0, np.nan)
        expected_mean = float(np.nanmean(expected_field))
        self.assertAlmostEqual(expected_mean, 2.8)
        old_field = np.where(valid & (r <= pp.RADIUS_KM) & np.isfinite(g0),
                             g0, np.nan)
        self.assertAlmostEqual(float(np.nanmean(old_field)), 1.0)
        self.assertNotAlmostEqual(expected_mean, 1.0)

        gain_fig = captured["fig6_gain"]
        ax = gain_fig.axes[0]
        mesh = [c for c in ax.collections if hasattr(c, "get_array")][0]
        got = self._mesh_grid(mesh, x.shape)
        self.assertAlmostEqual(got[1, 2], 10.0)
        self.assertTrue(np.isnan(got[1, 0]))
        self.assertTrue(np.isnan(got[0, 2]))
        self.assertTrue(np.isnan(got[2, 1]))
        mean_texts = [t.get_text() for t in ax.texts
                      if "Mean G" in t.get_text()]
        self.assertEqual(len(mean_texts), 1)
        self.assertIn("Mean G = 2.8 K$^2$", mean_texts[0])
        self.assertIn(f"{expected_mean:.3g}", mean_texts[0])

        detail_fig = captured["fig6_00_detail"]
        inc_ax = detail_fig.axes[0]
        inc_mesh = [c for c in inc_ax.collections
                    if hasattr(c, "get_array")][0]
        inc_got = self._mesh_grid(inc_mesh, x.shape)
        self.assertAlmostEqual(inc_got[1, 2], 5.0)
        self.assertTrue(np.isnan(inc_got[1, 0]))
        self.assertTrue(np.isnan(inc_got[0, 2]))
        self.assertTrue(np.isnan(inc_got[2, 1]))
        pp.plt.close(gain_fig)
        pp.plt.close(detail_fig)

    # ---- fig7 evolution ----
    def test_fig7_evolution(self):
        fig = self.captured["fig7_evolution"]
        self.assertEqual(len(fig.axes), 12)
        axes = np.array(fig.axes[:12]).reshape(4, 3)
        self.assertEqual(self._panel_letters(fig.axes[:12]), list("abcdefghijkl"))
        self.assertEqual([axes[0, c].get_title() for c in range(3)],
                         ["00 UTC", "03 UTC", "06 UTC"])
        self.assertEqual(len(fig.legends), 1)
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()],
                         ["WC-EAKF", "WC-QCF_RHF", "SC-EAKF", "SC-QCF_RHF"])
        title = fig._suptitle.get_text()
        self.assertIn("d02", title)
        self.assertNotIn("d01", title)
        self.assertIn("Ensemble-mean RMSE", title)

        for row_idx, var in enumerate(pp.VARIABLES):
            ylabel = axes[row_idx, 0].get_ylabel()
            self.assertIn(var, ylabel)
            self.assertIn(pp.VARIABLE_NOTES[var], ylabel)
            self.assertIn("Ensemble-mean RMSE", ylabel)
            if var == "HFX":
                self.assertIn("W m$^{-2}$", ylabel)
            else:
                self.assertIn("(K)", ylabel)
            for col_idx in range(3):
                self.assertEqual(axes[row_idx, col_idx].get_ylabel(),
                                 ylabel if col_idx == 0 else "")
        self.assertIn("ocean", axes[0, 0].get_ylabel())
        self.assertIn("ocean", axes[1, 0].get_ylabel())
        self.assertIn("ocean", axes[2, 0].get_ylabel())
        self.assertIn("not ocean-only", axes[3, 0].get_ylabel())
        self.assertEqual(axes[3, 0].get_xlabel(), "Forecast lead time (h)")
        for ax in axes.flat:
            self.assertFalse(any("Lead 0" in t.get_text() for t in ax.texts))
            extra_texts = [
                t.get_text() for t in ax.texts
                if not (t.get_text().startswith("(")
                        and t.get_text().endswith(")")
                        and len(t.get_text()) == 3)
            ]
            self.assertEqual(extra_texts, [])
        footnote = " ".join(t.get_text() for t in fig.texts)
        self.assertIn("WRF domain d02", footnote)
        self.assertNotIn("d01", footnote)
        self.assertIn("Lead 0 h contains only OM_TMP analysis", footnote)
        self.assertIn("Ocean-only RMSE except T2", footnote)

        # shared axes
        for row_idx in range(4):
            ylims = [axes[row_idx, c].get_ylim() for c in range(3)]
            self.assertTrue(all(np.allclose(ylims[0], y) for y in ylims))
            self.assertLess(ylims[0][0], ylims[0][1])
        for col_idx in range(3):
            xlims = [axes[r, col_idx].get_xlim() for r in range(4)]
            self.assertTrue(all(np.allclose(xlims[0], x) for x in xlims))
        self.assertLessEqual(axes[0, 0].get_xlim()[0], 0.0)
        self.assertGreaterEqual(axes[0, 0].get_xlim()[1], 3.0)
        bottom_ticks = [t.get_text() for t in axes[3, 0].get_xticklabels()]
        self.assertEqual(bottom_ticks, ["0", "0.5", "1", "1.5", "2", "2.5", "3"])

        # curves: raw, unsmoothed values with original colours/styles
        for row_idx, var in enumerate(pp.VARIABLES):
            for col_idx, cycle in enumerate(pp.CYCLES):
                ax = axes[row_idx, col_idx]
                lines = ax.get_lines()
                self.assertEqual(len(lines) - 1, 4)  # plus lead-0 dashed marker
                curve_lines = [ln for ln in lines
                               if ln.get_label() in ("WC-EAKF", "WC-QCF_RHF",
                                                     "SC-EAKF", "SC-QCF_RHF")]
                self.assertEqual(len(curve_lines), 4)
                for line in curve_lines:
                    coupling, filt = line.get_label().split("-", 1)
                    sub = self.series[
                        (self.series["variable"] == var)
                        & (self.series["cycle"] == cycle)
                        & (self.series["coupling"] == coupling)
                        & (self.series["filter"] == filt)
                    ].sort_values("lead")
                    self.assertEqual(
                        line.get_color(), pp.EXP_COLORS[pp.COUPLING_EXPERIMENT[coupling]])
                    expected_style = ("-" if filt == "EAKF" else "--")
                    self.assertEqual(line.get_linestyle(), expected_style)
                    self.assertEqual(line.get_marker(), pp.FILTER_MARKERS[filt])
                    self.assertTrue(np.allclose(line.get_xdata(), sub["lead"].to_numpy(float)))
                    self.assertTrue(np.allclose(line.get_ydata(), sub["rmse"].to_numpy(float)))
                var_series = self.series[self.series["variable"] == var]
                if var == "OM_TMP":
                    self.assertTrue((var_series["lead"] == 0.0).any())
                else:
                    self.assertFalse((var_series["lead"] == 0.0).any())
        self.assert_layout_clear_at_300dpi(fig, 12)

    # ---- interaction table ----
    def test_interaction_csv(self):
        path = self.out_dir / "fig7_interaction.csv"
        self.assertTrue(path.is_file())
        df = pd.read_csv(path)
        self.assertEqual(list(df.columns), list(pp.INTERACTION_COLUMNS))
        expected_rows = (3 * 7) + 3 * (3 * 6)
        self.assertEqual(len(df), expected_rows)
        zero_rows = df[np.isclose(df["lead"], 0.0)]
        self.assertEqual(set(zero_rows["variable"]), {"OM_TMP"})
        self.assertEqual(len(zero_rows), 3)
        self.assertFalse(df.duplicated(subset=["variable", "cycle", "lead"]).any())
        for row in df.itertuples(index=False):
            sub = self.series[
                (self.series["variable"] == row.variable)
                & (self.series["cycle"] == row.cycle)
                & np.isclose(self.series["lead"], row.lead)
            ]
            def adv(coupling):
                e = sub[(sub["coupling"] == coupling)
                        & (sub["filter"] == "EAKF")]["rmse"].iloc[0]
                q = sub[(sub["coupling"] == coupling)
                        & (sub["filter"] == "QCF_RHF")]["rmse"].iloc[0]
                return float(e - q)
            aw, as_ = adv("WC"), adv("SC")
            self.assertAlmostEqual(row.advantage_wc, aw, places=10)
            self.assertAlmostEqual(row.advantage_sc, as_, places=10)
            self.assertAlmostEqual(row.advantage_sc_minus_wc, as_ - aw, places=10)
            self.assertGreater(row.advantage_wc, 0.0)
            self.assertGreater(row.advantage_sc, 0.0)
        # row ordering: variables in canonical order, cycles, ascending lead
        self.assertEqual(list(dict.fromkeys(df["variable"])), list(pp.VARIABLES))
        for (var, cycle), sub in df.groupby(["variable", "cycle"], sort=False):
            self.assertTrue(np.all(np.diff(sub["lead"].to_numpy()) > 0))

    # ---- output files ----
    def test_output_files(self):
        stems = ("fig5_correlation", "fig6_gain", "fig6_00_detail", "fig7_evolution")
        for stem in stems:
            png = self.out_dir / f"{stem}.png"
            pdf = self.out_dir / f"{stem}.pdf"
            self.assertTrue(png.is_file(), msg=stem)
            self.assertTrue(pdf.is_file(), msg=stem)
            self.assertGreater(png.stat().st_size, 50000, msg=stem)
            header = png.read_bytes()[:24]
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", header[16:24])
            self.assertGreater(width, 2500, msg=stem)
            self.assertGreater(height, 1700, msg=stem)
            self.assertGreater(pdf.stat().st_size, 20000, msg=stem)
            self.assertEqual(pdf.read_bytes()[:4], b"%PDF")
        self.assertTrue((self.out_dir / "fig7_interaction.csv").is_file())

    # ---- validation errors ----
    def test_validation_errors(self):
        sites_path = self.out_dir / "fig5_sites.csv"
        good_sites = pd.read_csv(sites_path, dtype={"raw_id": str})
        bad = good_sites.copy()
        idx = bad[(bad["cycle"] == 0) & (bad["filter"] == "QCF_RHF")
                  & (bad["raw_id"] == "S01")].index[0]
        bad.loc[idx, "x"] += 1.0
        p = self.root / "bad_xy.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "x/y mismatch"):
            pp.pair_sites(pp.load_sites(p), p)

        bad = pd.concat([good_sites, good_sites.iloc[[0]]], ignore_index=True)
        p = self.root / "bad_dup.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pp.load_sites(p)

        bad = good_sites.copy()
        bad.loc[0, "used"] = 2
        p = self.root / "bad_used.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "0/1"):
            pp.load_sites(p)

        bad = good_sites.drop(columns=["cov"])
        p = self.root / "bad_col.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            pp.load_sites(p)

        bad = good_sites.copy()
        bad.loc[0, "filter"] = "OTHER"
        p = self.root / "bad_filter.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "unexpected filter"):
            pp.load_sites(p)

        # fig6 validation
        src = self.out_dir / "fig6_00.npz"
        with np.load(src, allow_pickle=False) as npz:
            arrays = {k: np.asarray(npz[k]) for k in npz.files}
        p = self.root / "missing_key.npz"
        np.savez(p, **{k: v for k, v in arrays.items() if k != "gain"})
        with self.assertRaisesRegex(ValueError, "missing arrays"):
            pp.load_fig6(p)
        p = self.root / "bad_shape.npz"
        bad_arrays = dict(arrays)
        bad_arrays["gain"] = np.zeros((2, 3, 3))
        np.savez(p, **bad_arrays)
        with self.assertRaisesRegex(ValueError, "shape"):
            pp.load_fig6(p)
        p = self.root / "bad_x.npz"
        bad_arrays = dict(arrays)
        bad_arrays["x"] = np.zeros(5)
        np.savez(p, **bad_arrays)
        with self.assertRaisesRegex(ValueError, "2D"):
            pp.load_fig6(p)
        p = self.root / "bad_nr.npz"
        bad_arrays = dict(arrays)
        bad_arrays["nr"] = np.zeros((2,) + arrays["x"].shape)
        np.savez(p, **bad_arrays)
        with self.assertRaisesRegex(ValueError, "nr shape"):
            pp.load_fig6(p)

        # fig7 validation
        series_path = self.out_dir / "fig7_series.csv"
        good_series = pd.read_csv(series_path)
        bad = good_series.copy()
        new_row = bad[(bad["variable"] == "TSK") & (bad["coupling"] == "WC")
                      & (bad["filter"] == "EAKF") & (bad["cycle"] == 0)].iloc[0].copy()
        new_row["lead"] = 0.0
        bad = pd.concat([bad, pd.DataFrame([new_row])], ignore_index=True)
        p = self.root / "bad_lead0.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "lead 0"):
            pp.load_series(p)

        bad = good_series.copy()
        bad.loc[0, "variable"] = "OTHER"
        p = self.root / "bad_var.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "unexpected variable"):
            pp.load_series(p)

        bad = pd.concat([good_series, good_series.iloc[[0]]], ignore_index=True)
        p = self.root / "bad_series_dup.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pp.load_series(p)

        bad = good_series.copy()
        bad.loc[0, "rmse"] = np.nan
        p = self.root / "bad_rmse.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pp.load_series(p)

        bad = good_series.copy()
        bad.loc[0, "lead"] = 0.25
        p = self.root / "bad_lead.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "lead values"):
            pp.load_series(p)

        bad = good_series.copy()
        bad.loc[0, "cycle"] = 1
        p = self.root / "bad_cycle.csv"
        bad.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "unexpected cycle"):
            pp.load_series(p)

        # missing input in empty out-dir
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            pp.main(["--out-dir", str(empty)])


if __name__ == "__main__":
    unittest.main()
