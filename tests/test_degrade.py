from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.degrade import apply_line_in_degradation, line_in_degradation_profiles
from bass_pitch.notes import midi_to_frequency
from bass_pitch.verifier import margin_for_allowed_set, score_clip


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(y, dtype=np.float32)))))


class DegradationTests(unittest.TestCase):
    def test_all_line_in_profiles_return_finite_audio(self) -> None:
        sr = 44100
        t = np.arange(sr, dtype=np.float32) / sr
        y = 0.3 * np.sin(2.0 * np.pi * 55.0 * t).astype(np.float32)
        for profile in line_in_degradation_profiles():
            with self.subTest(profile=profile):
                out_sr, out = apply_line_in_degradation(y, sr, profile)
                self.assertGreater(out_sr, 0)
                self.assertGreater(len(out), 0)
                self.assertTrue(np.all(np.isfinite(out)))
                self.assertLessEqual(float(np.max(np.abs(out))), 1.0001)

    def test_sample_rate_profiles_change_rate(self) -> None:
        y = np.zeros(44100, dtype=np.float32)
        sr_16k, y_16k = apply_line_in_degradation(y, 44100, "sr_16k")
        sr_8k, y_8k = apply_line_in_degradation(y, 44100, "sr_8k")
        self.assertEqual(sr_16k, 16000)
        self.assertEqual(sr_8k, 8000)
        self.assertAlmostEqual(len(y_16k) / sr_16k, 1.0, places=3)
        self.assertAlmostEqual(len(y_8k) / sr_8k, 1.0, places=3)

    def test_instrument_noise_profiles_match_declared_snr(self) -> None:
        sr = 44100
        t = np.arange(sr, dtype=np.float32) / sr
        y = 0.25 * np.sin(2.0 * np.pi * 110.0 * t).astype(np.float32)
        for profile, expected_snr in (
            ("single_coil_hum_50_snr40", 40.0),
            ("bad_ground_buzz_50_snr30", 30.0),
        ):
            with self.subTest(profile=profile):
                _, out = apply_line_in_degradation(y, sr, profile, seed=123)
                noise = out - y
                actual_snr = 20.0 * np.log10(_rms(y) / _rms(noise))
                self.assertAlmostEqual(actual_snr, expected_snr, delta=0.7)

    def test_f0_verifier_accepts_lowpassed_bass_note(self) -> None:
        sr = 22050
        midi = 33
        frequency = midi_to_frequency(midi)
        t = np.arange(int(sr * 0.5), dtype=np.float32) / sr
        envelope = np.minimum(1.0, t / 0.01) * np.exp(-0.8 * t)
        y = (
            np.sin(2.0 * np.pi * frequency * t)
            + 0.35 * np.sin(4.0 * np.pi * frequency * t)
            + 0.12 * np.sin(6.0 * np.pi * frequency * t)
        ).astype(np.float32)
        y = y * envelope.astype(np.float32)
        _, y = apply_line_in_degradation(y, sr, "lowpass_500")
        candidate_midis = tuple(range(28, 49))
        scores = score_clip(
            y,
            sr,
            candidate_midis=candidate_midis,
            frame_length=4096,
            hop_length=1024,
            fmax=500.0,
            methods=("f0_yin", "f0_autocorrelation"),
        )
        for method in ("f0_yin", "f0_autocorrelation"):
            margin, best_allowed, _, _, _ = margin_for_allowed_set(
                scores.method_scores[method],
                candidate_midis,
                {midi},
            )
            self.assertEqual(best_allowed, midi)
            self.assertGreater(margin, 0.0)

    def test_tone_robust_verifier_accepts_lowpassed_bass_note(self) -> None:
        sr = 22050
        midi = 33
        frequency = midi_to_frequency(midi)
        t = np.arange(int(sr * 0.5), dtype=np.float32) / sr
        y = np.sin(2.0 * np.pi * frequency * t).astype(np.float32)
        _, y = apply_line_in_degradation(y, sr, "lowpass_500")
        candidate_midis = tuple(range(28, 49))
        scores = score_clip(
            y,
            sr,
            candidate_midis=candidate_midis,
            frame_length=4096,
            hop_length=1024,
            fmax=500.0,
            methods=("tone_robust",),
        )
        margin, best_allowed, _, _, _ = margin_for_allowed_set(
            scores.method_scores["tone_robust"],
            candidate_midis,
            {midi},
        )
        self.assertEqual(best_allowed, midi)
        self.assertGreater(margin, 0.0)


if __name__ == "__main__":
    unittest.main()
