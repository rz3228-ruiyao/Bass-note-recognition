"""Target-conditioned pitch verification for bass notes.

The regular benchmark asks "which MIDI is this?".  A practice app often asks a
smaller question: "does this audio match the current target note or whitelist?".
This module scores that question directly by comparing candidate MIDI notes with
the harmonic evidence in a clip.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from .audio import frame_audio, rms_energy
from .notes import frequency_to_midi, midi_to_frequency


SPECTRAL_VERIFIER_METHODS: tuple[str, ...] = ("hps_margin", "harmonic_template", "combined_margin")
F0_VERIFIER_METHODS: tuple[str, ...] = ("f0_yin", "f0_autocorrelation")
DERIVED_VERIFIER_METHODS: tuple[str, ...] = ("tone_robust",)
VERIFIER_METHODS: tuple[str, ...] = (*SPECTRAL_VERIFIER_METHODS, *F0_VERIFIER_METHODS, *DERIVED_VERIFIER_METHODS)


@dataclass(frozen=True)
class ClipScores:
    candidate_midis: tuple[int, ...]
    method_scores: dict[str, np.ndarray]
    elapsed_s: float
    duration_s: float
    voiced_frames: int


def _next_pow2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def _candidate_index(candidate_midis: tuple[int, ...]) -> dict[int, int]:
    return {midi: index for index, midi in enumerate(candidate_midis)}


def _local_max(values: np.ndarray, freqs: np.ndarray, frequency_hz: float, cents_window: float) -> float:
    low = frequency_hz / (2.0 ** (cents_window / 1200.0))
    high = frequency_hz * (2.0 ** (cents_window / 1200.0))
    start = int(np.searchsorted(freqs, low, side="left"))
    stop = int(np.searchsorted(freqs, high, side="right"))
    if stop <= start:
        index = int(np.clip(round(frequency_hz / freqs[1]), 0, len(values) - 1)) if len(freqs) > 1 else 0
        return float(values[index])
    start = max(0, start)
    stop = min(len(values), stop)
    return float(np.max(values[start:stop]))


def _robust_z(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(values)
    local = values[mask]
    median = float(np.median(local))
    mad = float(np.median(np.abs(local - median)))
    scale = max(1e-6, 1.4826 * mad)
    return (values - median) / scale


def _candidate_scores_from_f0(
    f0s: np.ndarray,
    *,
    candidate_midis: tuple[int, ...],
    fmin: float,
    fmax: float,
) -> np.ndarray:
    voiced = np.asarray(f0s, dtype=np.float64)
    voiced = voiced[np.isfinite(voiced) & (voiced >= fmin) & (voiced <= fmax)]
    if len(voiced) == 0:
        return np.full(len(candidate_midis), np.nan, dtype=np.float64)
    midi_estimate = float(np.median([frequency_to_midi(float(f0)) for f0 in voiced]))
    candidates = np.asarray(candidate_midis, dtype=np.float64)
    return -np.abs(candidates - midi_estimate)


def _f0_algorithm_scores(
    y: np.ndarray,
    sr: int,
    *,
    algorithm: str,
    candidate_midis: tuple[int, ...],
    frame_length: int,
    hop_length: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    from .algorithms import ALGORITHMS

    detector = ALGORITHMS[algorithm].detector
    f0s = detector(
        y,
        sr,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    return _candidate_scores_from_f0(f0s, candidate_midis=candidate_midis, fmin=fmin, fmax=fmax)


def _band_power_ratio(
    y: np.ndarray,
    sr: int,
    *,
    numerator_low_hz: float,
    numerator_high_hz: float,
    denominator_low_hz: float,
    denominator_high_hz: float,
) -> float:
    x = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    x = x - float(np.mean(x))
    x = x * np.hanning(len(x))
    n_fft = max(2048, _next_pow2(len(x) * 2))
    mag2 = np.square(np.abs(np.fft.rfft(x, n=n_fft)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))

    def band_power(low_hz: float, high_hz: float) -> float:
        mask = (freqs >= low_hz) & (freqs < high_hz)
        return float(np.sum(mag2[mask]))

    numerator = band_power(numerator_low_hz, numerator_high_hz)
    denominator = band_power(denominator_low_hz, denominator_high_hz)
    return numerator / max(denominator, 1e-20)


def _frame_method_scores(
    frame: np.ndarray,
    sr: int,
    *,
    candidate_midis: tuple[int, ...],
    n_fft: int,
    n_harmonics: int,
    hps_harmonics: int,
    cents_window: float,
    fmin: float,
    fmax: float,
    max_harmonic_hz: float,
) -> dict[str, np.ndarray]:
    x = np.asarray(frame, dtype=np.float64)
    x = x - float(np.mean(x))
    x = x * np.hanning(len(x))
    mag = np.abs(np.fft.rfft(x, n=n_fft)) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    log_mag = np.log(mag)

    search_mask = (freqs >= fmin) & (freqs <= fmax)
    hps = log_mag.copy()
    for harmonic in range(2, hps_harmonics + 1):
        usable = len(log_mag) // harmonic
        hps[:usable] += log_mag[::harmonic][:usable]
    hps_z = _robust_z(hps, search_mask)

    template_scores = np.full(len(candidate_midis), np.nan, dtype=np.float64)
    hps_scores = np.full(len(candidate_midis), np.nan, dtype=np.float64)
    harmonic_mask = (freqs >= fmin) & (freqs <= min(max_harmonic_hz, freqs[-1]))
    log_mag_z = _robust_z(log_mag, harmonic_mask)

    for index, midi in enumerate(candidate_midis):
        f0 = midi_to_frequency(midi)
        if f0 < fmin or f0 > fmax:
            continue
        hps_scores[index] = _local_max(hps_z, freqs, f0, cents_window)

        weighted_sum = 0.0
        weight_total = 0.0
        for harmonic in range(1, n_harmonics + 1):
            frequency_hz = f0 * harmonic
            if frequency_hz > max_harmonic_hz or frequency_hz >= freqs[-1]:
                break
            weight = 1.0 / math.sqrt(float(harmonic))
            weighted_sum += weight * _local_max(log_mag_z, freqs, frequency_hz, cents_window)
            weight_total += weight
        if weight_total > 0.0:
            template_scores[index] = weighted_sum / weight_total

    combined_sum = np.zeros(len(candidate_midis), dtype=np.float64)
    combined_count = np.zeros(len(candidate_midis), dtype=np.int64)
    for scores in (hps_scores, template_scores):
        finite = np.isfinite(scores)
        if np.any(finite):
            local = scores[finite]
            scale = max(1e-6, float(np.std(local)))
            combined_sum[finite] += (scores[finite] - float(np.mean(local))) / scale
            combined_count[finite] += 1
    combined = np.full(len(candidate_midis), np.nan, dtype=np.float64)
    finite_combined = combined_count > 0
    combined[finite_combined] = combined_sum[finite_combined] / combined_count[finite_combined]
    return {
        "hps_margin": hps_scores,
        "harmonic_template": template_scores,
        "combined_margin": combined,
    }


def score_clip(
    y: np.ndarray,
    sr: int,
    *,
    candidate_midis: tuple[int, ...],
    frame_length: int = 4096,
    hop_length: int = 1024,
    energy_threshold: float = 0.08,
    n_harmonics: int = 10,
    hps_harmonics: int = 5,
    cents_window: float = 25.0,
    fmin: float = 35.0,
    fmax: float = 500.0,
    max_harmonic_hz: float = 5000.0,
    methods: tuple[str, ...] | list[str] | None = None,
    tone_lowpass_high_mid_ratio: float = 1e-4,
    tone_hum50_low_ratio: float = 0.4,
    tone_hum60_low_ratio: float = 0.35,
) -> ClipScores:
    start = time.perf_counter()
    requested_methods = tuple(methods) if methods is not None else SPECTRAL_VERIFIER_METHODS
    unknown_methods = sorted(set(requested_methods) - set(VERIFIER_METHODS))
    if unknown_methods:
        raise KeyError(f"Unknown verifier methods: {', '.join(unknown_methods)}")
    needs_tone_robust = "tone_robust" in requested_methods
    spectral_needed = set(method for method in requested_methods if method in SPECTRAL_VERIFIER_METHODS)
    f0_needed = set(method for method in requested_methods if method in F0_VERIFIER_METHODS)
    if needs_tone_robust:
        spectral_needed.add("combined_margin")
        f0_needed.add("f0_autocorrelation")
    requested_spectral = tuple(method for method in SPECTRAL_VERIFIER_METHODS if method in spectral_needed)
    requested_f0 = tuple(method for method in F0_VERIFIER_METHODS if method in f0_needed)

    y = np.asarray(y, dtype=np.float32)
    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    duration_s = len(y) / float(sr) if sr else 0.0
    if len(frames) == 0:
        elapsed_s = time.perf_counter() - start
        empty = np.full(len(candidate_midis), np.nan, dtype=np.float64)
        return ClipScores(
            candidate_midis=candidate_midis,
            method_scores={method: empty.copy() for method in requested_methods},
            elapsed_s=elapsed_s,
            duration_s=duration_s,
            voiced_frames=0,
        )

    energies = rms_energy(frames)
    max_energy = float(np.max(energies)) if len(energies) else 0.0
    threshold = max_energy * energy_threshold
    voiced = energies >= threshold if max_energy > 0.0 else np.zeros(len(frames), dtype=bool)
    if not np.any(voiced):
        voiced[:] = True

    method_scores: dict[str, np.ndarray] = {}
    n_fft = max(8192, _next_pow2(frame_length * 4))
    per_method_frames: dict[str, list[np.ndarray]] = {method: [] for method in requested_spectral}
    weights: list[float] = []
    if requested_spectral:
        for frame, energy, is_voiced in zip(frames, energies, voiced):
            if not bool(is_voiced):
                continue
            frame_scores = _frame_method_scores(
                frame,
                sr,
                candidate_midis=candidate_midis,
                n_fft=n_fft,
                n_harmonics=n_harmonics,
                hps_harmonics=hps_harmonics,
                cents_window=cents_window,
                fmin=fmin,
                fmax=fmax,
                max_harmonic_hz=max_harmonic_hz,
            )
            for method in requested_spectral:
                per_method_frames[method].append(frame_scores[method])
            weights.append(max(float(energy), 1e-12))

        weight_array = np.asarray(weights, dtype=np.float64)
        for method, score_frames in per_method_frames.items():
            if not score_frames:
                method_scores[method] = np.full(len(candidate_midis), np.nan, dtype=np.float64)
                continue
            stack = np.vstack(score_frames)
            out = np.full(len(candidate_midis), np.nan, dtype=np.float64)
            for index in range(len(candidate_midis)):
                values = stack[:, index]
                finite = np.isfinite(values)
                if np.any(finite):
                    out[index] = float(np.average(values[finite], weights=weight_array[finite]))
            method_scores[method] = out

    for method in requested_f0:
        algorithm = "yin" if method == "f0_yin" else "autocorrelation"
        method_scores[method] = _f0_algorithm_scores(
            y,
            sr,
            algorithm=algorithm,
            candidate_midis=candidate_midis,
            frame_length=frame_length,
            hop_length=hop_length,
            fmin=fmin,
            fmax=fmax,
        )

    if needs_tone_robust:
        high_mid_ratio = _band_power_ratio(
            y,
            sr,
            numerator_low_hz=800.0,
            numerator_high_hz=min(5000.0, sr * 0.5),
            denominator_low_hz=180.0,
            denominator_high_hz=800.0,
        )
        hum50_low_ratio = _band_power_ratio(
            y,
            sr,
            numerator_low_hz=48.0,
            numerator_high_hz=52.0,
            denominator_low_hz=30.0,
            denominator_high_hz=180.0,
        )
        hum60_low_ratio = _band_power_ratio(
            y,
            sr,
            numerator_low_hz=58.0,
            numerator_high_hz=62.0,
            denominator_low_hz=30.0,
            denominator_high_hz=180.0,
        )
        hum_like = hum50_low_ratio > tone_hum50_low_ratio or hum60_low_ratio > tone_hum60_low_ratio
        lowpass_like = high_mid_ratio < tone_lowpass_high_mid_ratio
        source_method = "f0_autocorrelation" if lowpass_like and not hum_like else "combined_margin"
        method_scores["tone_robust"] = method_scores[source_method].copy()

    method_scores = {method: method_scores[method] for method in requested_methods}
    return ClipScores(
        candidate_midis=candidate_midis,
        method_scores=method_scores,
        elapsed_s=time.perf_counter() - start,
        duration_s=duration_s,
        voiced_frames=int(np.sum(voiced)),
    )


def margin_for_allowed_set(
    scores: np.ndarray,
    candidate_midis: tuple[int, ...],
    allowed_midis: set[int],
) -> tuple[float, int | None, int | None, float, float]:
    index_by_midi = _candidate_index(candidate_midis)
    allowed_indices = [index_by_midi[midi] for midi in allowed_midis if midi in index_by_midi]
    disallowed_indices = [index for index, midi in enumerate(candidate_midis) if midi not in allowed_midis]
    if not allowed_indices or not disallowed_indices:
        return float("nan"), None, None, float("nan"), float("nan")

    allowed_scores = scores[allowed_indices]
    disallowed_scores = scores[disallowed_indices]
    if not np.any(np.isfinite(allowed_scores)) or not np.any(np.isfinite(disallowed_scores)):
        return float("nan"), None, None, float("nan"), float("nan")

    allowed_local = int(np.nanargmax(allowed_scores))
    disallowed_local = int(np.nanargmax(disallowed_scores))
    allowed_index = allowed_indices[allowed_local]
    disallowed_index = disallowed_indices[disallowed_local]
    allowed_score = float(scores[allowed_index])
    disallowed_score = float(scores[disallowed_index])
    return (
        allowed_score - disallowed_score,
        candidate_midis[allowed_index],
        candidate_midis[disallowed_index],
        allowed_score,
        disallowed_score,
    )
