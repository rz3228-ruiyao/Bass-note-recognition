from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.algorithms import CORE_ALGORITHMS, estimate_clip_pitch
from bass_pitch.notes import frequency_to_pitch_class, midi_to_frequency, midi_to_pitch_class


def synthetic_bass_note(
    midi: int,
    *,
    sr: int = 44100,
    duration_s: float = 1.2,
    weak_fundamental: bool = False,
) -> tuple[int, np.ndarray]:
    frequency = midi_to_frequency(midi)
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    attack = np.minimum(1.0, t / 0.015)
    decay = np.exp(-1.2 * t)
    envelope = attack * decay
    y = np.zeros_like(t)

    harmonic_amps = [1.0, 0.58, 0.34, 0.22, 0.14, 0.08]
    if weak_fundamental:
        harmonic_amps[0] = 0.18
    for harmonic, amp in enumerate(harmonic_amps, start=1):
        y += amp * np.sin(2.0 * math.pi * frequency * harmonic * t)
    y *= envelope
    y /= np.max(np.abs(y)) + 1e-12
    return sr, y.astype(np.float32)


class PitchAlgorithmTests(unittest.TestCase):
    def test_each_core_algorithm_classifies_12tet_pitch_class(self) -> None:
        test_midis = [28, 33, 38, 43, 49, 54]
        for name in CORE_ALGORITHMS:
            for midi in test_midis:
                with self.subTest(algorithm=name, midi=midi):
                    sr, y = synthetic_bass_note(midi)
                    frequency, _ = estimate_clip_pitch(y, sr, name, fmin=35.0, fmax=250.0)
                    self.assertTrue(np.isfinite(frequency), f"{name} returned no F0 for MIDI {midi}")
                    self.assertEqual(frequency_to_pitch_class(frequency), midi_to_pitch_class(midi))

    def test_hps_handles_weak_fundamental_pitch_class(self) -> None:
        sr, y = synthetic_bass_note(28, weak_fundamental=True)
        frequency, _ = estimate_clip_pitch(y, sr, "hps", fmin=35.0, fmax=250.0)
        self.assertTrue(np.isfinite(frequency))
        self.assertEqual(frequency_to_pitch_class(frequency), midi_to_pitch_class(28))

    def test_speed_smoke_for_each_core_algorithm(self) -> None:
        sr, y = synthetic_bass_note(33, duration_s=0.8)
        for name in CORE_ALGORITHMS:
            with self.subTest(algorithm=name):
                start = time.perf_counter()
                frequency, _ = estimate_clip_pitch(y, sr, name, fmin=35.0, fmax=250.0)
                elapsed = time.perf_counter() - start
                self.assertTrue(np.isfinite(frequency))
                self.assertLess(elapsed, 3.0, f"{name} took {elapsed:.3f}s on a 0.8s synthetic note")


if __name__ == "__main__":
    unittest.main()
