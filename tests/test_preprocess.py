from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.preprocess import apply_preprocess_chain


class PreprocessTests(unittest.TestCase):
    def test_preprocess_chains_preserve_length_and_finiteness(self) -> None:
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / sr
        y = 0.1 + 0.2 * np.sin(2.0 * np.pi * 55.0 * t).astype(np.float32)
        for chain in ("none", "dc", "dc+hp20", "notch50_60", "auto_hum_notch", "rms_norm", "clip_guard"):
            with self.subTest(chain=chain):
                out = apply_preprocess_chain(y, sr, chain)
                self.assertEqual(len(out), len(y))
                self.assertTrue(np.all(np.isfinite(out)))

    def test_dc_removal_reduces_mean(self) -> None:
        y = np.full(1000, 0.25, dtype=np.float32)
        out = apply_preprocess_chain(y, 22050, "dc")
        self.assertAlmostEqual(float(np.mean(out)), 0.0, places=6)

    def test_notch_reduces_target_tone(self) -> None:
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / sr
        hum = np.sin(2.0 * np.pi * 50.0 * t).astype(np.float32)
        out = apply_preprocess_chain(hum, sr, "notch50")
        self.assertLess(float(np.sqrt(np.mean(np.square(out)))), 0.25)


if __name__ == "__main__":
    unittest.main()
