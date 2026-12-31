#!/usr/bin/env python3
"""Regression test for DART obs_seq.final QC extraction in mwr_crosscorr."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import mwr_crosscorr as mcc

OBS_ERROR_VARIANCE = "  8.333613700000000E-002"


def _dart_block(obs_num: int, y: str, qc_first: int, qc: int) -> list[str]:
    lines = [f" OBS        {obs_num}"]
    lines.extend([f"  {y}"] * 11)
    lines.append(f"  {qc_first}")
    lines.append(f"  {qc}")
    lines.append("  -1 2 -1")
    lines.append("  obdef")
    lines.append("  loc3d")
    lines.append("  2.57 0.233 85000 2")
    lines.append("  kind")
    lines.append("  170")
    lines.append("  visir")
    lines.append("  192.1 69.2 -888888")
    lines.append("  0 152558")
    lines.append(OBS_ERROR_VARIANCE)
    return lines


class DartRealStructureQcTest(unittest.TestCase):
    def test_real_dart_structure_qc_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "obs_seq.final"
            lines = []
            lines.extend(_dart_block(1, "256.445", 0, 2))
            lines.extend(_dart_block(2, "257.445", 0, 7))
            path.write_text("\n".join(lines) + "\n")
            blocks = mcc.parse_obs_seq_final(path)
            self.assertEqual([b.obs_num for b in blocks], [1, 2])
            self.assertEqual([b.y for b in blocks], [256.445, 257.445])
            self.assertEqual([(b.qc_first, b.qc) for b in blocks],
                             [(0, 2), (0, 7)])

    def test_trailing_variance_never_used_as_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "obs_seq.final"
            # Final QC 3 is invalid even though metadata contains integer 2.
            lines = _dart_block(1, "256.445", 0, 3)
            path.write_text("\n".join(lines) + "\n")
            with self.assertRaises(mcc.CrossCorrError):
                mcc.parse_obs_seq_final(path)


if __name__ == "__main__":
    unittest.main()
