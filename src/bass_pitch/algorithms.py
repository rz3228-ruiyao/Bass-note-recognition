"""Pitch detectors used by the bass benchmark.

All core detectors return frame-level F0 estimates in Hz. The benchmark then
collapses voiced frames to one pitch class per note/segment.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from dataclasses import dataclass
import io
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio import frame_audio, rms_energy
from .notes import midi_to_frequency


@dataclass(frozen=True)
class PitchAlgorithm:
    name: str
    detector: Callable[..., np.ndarray]
    description: str
    optional_dependency: str | None = None


def _next_pow2(value: int) -> int:
    return 1 << (int(value) - 1).bit_length()


def _parabolic_offset(values: np.ndarray, index: int) -> float:
    if index <= 0 or index >= len(values) - 1:
        return 0.0
    left, center, right = float(values[index - 1]), float(values[index]), float(values[index + 1])
    denom = left - 2.0 * center + right
    if abs(denom) < 1e-20:
        return 0.0
    return 0.5 * (left - right) / denom


def _ipdft_2point_offset(magnitude: np.ndarray, index: int) -> float:
    """Two-point IpDFT offset used by the MATLAB reference script."""

    if index <= 0 or index >= len(magnitude) - 1:
        return 0.0
    left = float(abs(magnitude[index - 1]))
    center = float(abs(magnitude[index]))
    right = float(abs(magnitude[index + 1]))
    if center <= 1e-20:
        return 0.0
    if right > left:
        denom = center + right
        offset = (2.0 * right - center) / denom if denom > 1e-20 else 0.0
    else:
        denom = center + left
        offset = (center - 2.0 * left) / denom if denom > 1e-20 else 0.0
    return float(np.clip(offset, -0.5, 0.5))


def _i3pdft_offset(magnitude: np.ndarray, index: int) -> float:
    """Three-point IpDFT offset for Hann-windowed single-peak spectra."""

    if index <= 0 or index >= len(magnitude) - 1:
        return 0.0
    left = float(abs(magnitude[index - 1]))
    center = float(abs(magnitude[index]))
    right = float(abs(magnitude[index + 1]))
    if center <= 1e-20:
        return 0.0
    delta_right = center - right
    delta_left = center - left
    if abs(delta_left) <= 1e-20:
        return 0.0
    la = delta_right / delta_left - 1.0
    if abs(la) <= 1e-12 or not math.isfinite(la):
        return 0.0
    root_arg = (3.0 * la + 6.0) ** 2 + 16.0 * la * la
    if root_arg < 0:
        return 0.0
    offset = ((3.0 * la + 6.0) - math.sqrt(root_arg)) / (4.0 * la)
    if not math.isfinite(offset):
        return 0.0
    return float(np.clip(offset, -0.5, 0.5))


def _valid_frame(frame: np.ndarray) -> bool:
    return len(frame) > 0 and np.isfinite(frame).all() and float(np.max(np.abs(frame))) > 1e-7


def _prepare_frame(frame: np.ndarray, remove_dc: bool = True, window: bool = True) -> np.ndarray:
    x = np.asarray(frame, dtype=np.float64)
    if remove_dc:
        x = x - float(np.mean(x))
    if window:
        x = x * np.hanning(len(x))
    return x


def _candidate_frequencies(fmin: float, fmax: float, cents_step: float = 10.0) -> np.ndarray:
    if fmin <= 0 or fmax <= fmin:
        return np.zeros(0, dtype=np.float64)
    midi_step = cents_step / 100.0
    midi_min = 69.0 + 12.0 * math.log2(fmin / 440.0)
    midi_max = 69.0 + 12.0 * math.log2(fmax / 440.0)
    start = math.ceil(midi_min / midi_step) * midi_step
    stop = math.floor(midi_max / midi_step) * midi_step
    if stop < start:
        return np.asarray([math.sqrt(fmin * fmax)], dtype=np.float64)
    midi_values = np.arange(start, stop + midi_step * 0.5, midi_step, dtype=np.float64)
    return 440.0 * (2.0 ** ((midi_values - 69.0) / 12.0))


def _prime_numbers_up_to(limit: int) -> list[int]:
    primes: list[int] = []
    for candidate in range(2, limit + 1):
        for prime in primes:
            if prime * prime > candidate:
                break
            if candidate % prime == 0:
                break
        else:
            primes.append(candidate)
            continue
        if any(candidate % prime == 0 for prime in primes if prime * prime <= candidate):
            continue
        primes.append(candidate)
    return primes


def _local_maxima(values: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] > values[2:])) + 1


def _framewise(
    y: np.ndarray,
    sr: int,
    frame_estimator: Callable[[np.ndarray, int, float, float], float],
    *,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
    energy_threshold: float = 0.08,
) -> np.ndarray:
    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    if len(frames) == 0:
        return np.zeros(0, dtype=np.float32)

    energies = rms_energy(frames)
    max_energy = float(np.max(energies)) if len(energies) else 0.0
    if max_energy <= 0:
        return np.full(len(frames), np.nan, dtype=np.float32)

    f0s: list[float] = []
    threshold = max_energy * energy_threshold
    for frame, energy in zip(frames, energies):
        if energy < threshold:
            f0s.append(float("nan"))
            continue
        f0s.append(frame_estimator(frame, sr, fmin, fmax))
    return np.asarray(f0s, dtype=np.float32)


def _align_f0_to_frames(
    f0: np.ndarray,
    timestamps_s: np.ndarray,
    y: np.ndarray,
    sr: int,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    target_frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    n_targets = len(target_frames)
    if n_targets == 0:
        return np.zeros(0, dtype=np.float32)
    values = np.asarray(f0, dtype=np.float32)
    times = np.asarray(timestamps_s, dtype=np.float64)
    out = np.full(n_targets, np.nan, dtype=np.float32)
    if len(values) == 0 or len(times) == 0:
        return out
    target_times = (np.arange(n_targets, dtype=np.float64) * float(hop_length) + 0.5 * float(frame_length)) / float(sr)
    median_step = float(np.median(np.diff(times))) if len(times) > 1 else float(hop_length) / float(sr)
    max_distance = max(2.0 * median_step, 2.0 * float(hop_length) / float(sr))
    nearest = np.searchsorted(times, target_times)
    for index, target_time in enumerate(target_times):
        candidates: list[int] = []
        if nearest[index] < len(times):
            candidates.append(int(nearest[index]))
        if nearest[index] > 0:
            candidates.append(int(nearest[index] - 1))
        if not candidates:
            continue
        best = min(candidates, key=lambda candidate: abs(float(times[candidate]) - float(target_time)))
        if abs(float(times[best]) - float(target_time)) <= max_distance:
            out[index] = values[best]
    return out


def _fft_peak_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    return _fft_peak_frame_with_offset(frame, sr, fmin, fmax, "parabolic")


def _fft_peak_frame_with_offset(frame: np.ndarray, sr: int, fmin: float, fmax: float, offset_method: str) -> float:
    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame)
    n_fft = max(8192, _next_pow2(len(x) * 4))
    spectrum = np.abs(np.fft.rfft(x, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return float("nan")
    start = int(np.flatnonzero(mask)[0])
    stop = int(np.flatnonzero(mask)[-1]) + 1
    local = spectrum[start:stop]
    if float(np.max(local)) <= 1e-12:
        return float("nan")
    local_index = int(np.argmax(local))
    index = start + local_index
    if offset_method == "ipdft":
        offset = _ipdft_2point_offset(spectrum, index)
    elif offset_method == "i3pdft":
        offset = _i3pdft_offset(spectrum, index)
    else:
        offset = _parabolic_offset(np.log(spectrum + 1e-12), index)
    return float((index + offset) * sr / n_fft)


def fft_peak(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _fft_peak_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def fft_ipdft(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        lambda frame, frame_sr, frame_fmin, frame_fmax: _fft_peak_frame_with_offset(
            frame, frame_sr, frame_fmin, frame_fmax, "ipdft"
        ),
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def fft_i3pdft(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        lambda frame, frame_sr, frame_fmin, frame_fmax: _fft_peak_frame_with_offset(
            frame, frame_sr, frame_fmin, frame_fmax, "i3pdft"
        ),
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _hps_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float, harmonics: int = 5) -> float:
    return _hps_frame_with_offset(frame, sr, fmin, fmax, "parabolic", harmonics=harmonics)


def _hps_frame_with_offset(
    frame: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    offset_method: str,
    harmonics: int = 5,
) -> float:
    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame)
    n_fft = max(16384, _next_pow2(len(x) * 4))
    mag = np.abs(np.fft.rfft(x, n=n_fft)) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    hps = np.log(mag)
    for harmonic in range(2, harmonics + 1):
        usable = len(mag) // harmonic
        hps[:usable] += np.log(mag[::harmonic][:usable])

    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return float("nan")
    start = int(np.flatnonzero(mask)[0])
    stop = int(np.flatnonzero(mask)[-1]) + 1
    local = hps[start:stop]
    index = start + int(np.argmax(local))
    if offset_method == "ipdft":
        # The IpDFT formulas expect positive peak magnitudes. HPS is a
        # log-domain pseudo-spectrum, so use a locally normalized geometric
        # mean curve. This is experimental; it refines the HPS peak but does
        # not change which candidate peak won.
        hps_mag = np.exp((hps - float(np.max(hps))) / max(1, harmonics))
        offset = _ipdft_2point_offset(hps_mag, index)
    elif offset_method == "i3pdft":
        hps_mag = np.exp((hps - float(np.max(hps))) / max(1, harmonics))
        offset = _i3pdft_offset(hps_mag, index)
    else:
        offset = _parabolic_offset(hps, index)
    return float((index + offset) * sr / n_fft)


def harmonic_product_spectrum(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _hps_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def hps_ipdft(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        lambda frame, frame_sr, frame_fmin, frame_fmax: _hps_frame_with_offset(
            frame, frame_sr, frame_fmin, frame_fmax, "ipdft"
        ),
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def hps_i3pdft(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        lambda frame, frame_sr, frame_fmin, frame_fmax: _hps_frame_with_offset(
            frame, frame_sr, frame_fmin, frame_fmax, "i3pdft"
        ),
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _autocorrelation_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame)
    corr = np.correlate(x, x, mode="full")[len(x) - 1 :]
    if corr[0] <= 1e-12:
        return float("nan")
    corr = corr / corr[0]
    min_tau = max(1, int(math.floor(sr / fmax)))
    max_tau = min(len(corr) - 2, int(math.ceil(sr / fmin)))
    if max_tau <= min_tau:
        return float("nan")
    search = corr[min_tau : max_tau + 1]
    tau = min_tau + int(np.argmax(search))
    offset = _parabolic_offset(corr, tau)
    refined_tau = max(1e-9, tau + offset)
    return float(sr / refined_tau)


def autocorrelation(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _autocorrelation_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _yin_difference(frame: np.ndarray, max_tau: int) -> np.ndarray:
    x = np.asarray(frame, dtype=np.float64)
    diff = np.zeros(max_tau + 1, dtype=np.float64)
    for tau in range(1, max_tau + 1):
        delta = x[:-tau] - x[tau:]
        diff[tau] = float(np.dot(delta, delta))
    return diff


def _yin_frame(
    frame: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    threshold: float = 0.12,
) -> float:
    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame, window=False)
    max_tau = min(len(x) - 2, int(math.ceil(sr / fmin)))
    min_tau = max(2, int(math.floor(sr / fmax)))
    if max_tau <= min_tau:
        return float("nan")

    diff = _yin_difference(x, max_tau)
    cumulative = np.cumsum(diff[1:])
    taus = np.arange(1, max_tau + 1, dtype=np.float64)
    cmndf = np.ones(max_tau + 1, dtype=np.float64)
    cmndf[1:] = diff[1:] * taus / np.maximum(cumulative, 1e-20)

    tau = None
    for candidate in range(min_tau, max_tau + 1):
        if cmndf[candidate] < threshold:
            while candidate + 1 <= max_tau and cmndf[candidate + 1] < cmndf[candidate]:
                candidate += 1
            tau = candidate
            break

    if tau is None:
        search = cmndf[min_tau : max_tau + 1]
        best = min_tau + int(np.argmin(search))
        if cmndf[best] > 0.45:
            return float("nan")
        tau = best

    offset = _parabolic_offset(cmndf, tau)
    refined_tau = max(1e-9, tau + offset)
    return float(sr / refined_tau)


def yin(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _yin_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _bass_adf_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    """Bass-oriented absolute-difference period search.

    This is a practical ADF/AMDF variant inspired by low-latency electric-bass
    pitch tracking: compare the waveform against delayed versions, normalize by
    local amplitude, then prefer the earliest strong periodicity candidate.
    """

    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame, window=False)
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-8:
        return float("nan")
    x = x / peak

    min_tau = max(2, int(math.floor(sr / fmax)))
    max_tau = min(len(x) // 2, int(math.ceil(sr / fmin)))
    if max_tau <= min_tau + 2:
        return float("nan")

    scores = np.full(max_tau + 1, -np.inf, dtype=np.float64)
    eps = 1e-12
    for tau in range(min_tau, max_tau + 1):
        left = x[:-tau]
        right = x[tau:]
        denom = float(np.mean(np.abs(left)) + np.mean(np.abs(right))) + eps
        adf = float(np.mean(np.abs(left - right))) / denom
        scores[tau] = 1.0 - adf

    candidates = _local_maxima(scores[min_tau : max_tau + 1]) + min_tau
    if len(candidates) == 0:
        candidates = np.array([min_tau + int(np.argmax(scores[min_tau : max_tau + 1]))])
    best_score = float(np.max(scores[candidates]))
    if not math.isfinite(best_score) or best_score < 0.08:
        return float("nan")

    # Choose the shortest period whose periodicity is close to the best score.
    # This guards against octave-down errors common in difference functions.
    strong = candidates[scores[candidates] >= best_score * 0.92]
    tau = int(np.min(strong)) if len(strong) else int(candidates[int(np.argmax(scores[candidates]))])

    offset = _parabolic_offset(scores, tau)
    refined_tau = max(1e-9, tau + offset)
    estimate = float(sr / refined_tau)
    return estimate if fmin <= estimate <= fmax else float("nan")


def bass_adf(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _bass_adf_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _swipe_prime_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    """SWIPE'-style prime-harmonic spectral template matching."""

    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame)
    n_fft = max(16384, _next_pow2(len(x) * 4))
    mag = np.abs(np.fft.rfft(x, n=n_fft)).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    if float(np.max(mag)) <= 1e-12:
        return float("nan")

    compressed = np.sqrt(mag + 1e-12)
    nyquist = sr / 2.0
    candidates = _candidate_frequencies(fmin, fmax, cents_step=10.0)
    if len(candidates) == 0:
        return float("nan")

    max_harmonic = max(2, min(23, int(nyquist // max(fmin, 1e-9))))
    prime_harmonics = np.asarray([1] + _prime_numbers_up_to(max_harmonic), dtype=np.float64)
    best_score = -np.inf
    best_f0 = float("nan")

    for f0 in candidates:
        harmonics = prime_harmonics[prime_harmonics * f0 <= nyquist]
        if len(harmonics) < 2:
            continue
        harmonic_freqs = harmonics * f0
        harmonic_mag = np.interp(harmonic_freqs, freqs, compressed)
        weights = 1.0 / np.sqrt(harmonics)
        positive = float(np.dot(weights, harmonic_mag) / np.sum(weights))

        # Penalize energy between the prime harmonics; this reduces octave and
        # subharmonic candidates whose extra predicted partials are not present.
        inter_freqs = (harmonics + 0.5) * f0
        inter_freqs = inter_freqs[inter_freqs <= nyquist]
        negative = float(np.mean(np.interp(inter_freqs, freqs, compressed))) if len(inter_freqs) else 0.0

        # A weak fundamental should not kill the score, but a clearly present
        # fundamental is useful evidence for electric bass.
        fundamental = float(np.interp(f0, freqs, compressed))
        score = positive + 0.15 * fundamental - 0.08 * negative
        if score > best_score:
            best_score = score
            best_f0 = float(f0)

    return best_f0 if math.isfinite(best_f0) else float("nan")


def swipe_prime(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _swipe_prime_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _spectral_peaks(freqs: np.ndarray, mag: np.ndarray, fmin: float, limit_hz: float) -> tuple[np.ndarray, np.ndarray]:
    if len(mag) < 3:
        return np.zeros(0), np.zeros(0)
    peak_idx = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])) + 1
    peak_idx = peak_idx[(freqs[peak_idx] >= fmin) & (freqs[peak_idx] <= limit_hz)]
    if len(peak_idx) == 0:
        return np.zeros(0), np.zeros(0)
    peak_mag = mag[peak_idx]
    threshold = max(float(np.max(peak_mag)) * 0.04, float(np.median(mag)) * 8.0)
    peak_idx = peak_idx[peak_mag >= threshold]
    if len(peak_idx) == 0:
        return np.zeros(0), np.zeros(0)
    peak_mag = mag[peak_idx]
    order = np.argsort(peak_mag)[::-1][:36]
    peak_idx = peak_idx[order]
    refined_freqs: list[float] = []
    refined_mags: list[float] = []
    log_mag = np.log(mag + 1e-12)
    for idx in peak_idx:
        offset = _parabolic_offset(log_mag, int(idx))
        refined_freqs.append(float((idx + offset) * (freqs[1] - freqs[0])))
        refined_mags.append(float(mag[idx]))
    order_freq = np.argsort(refined_freqs)
    return np.asarray(refined_freqs)[order_freq], np.asarray(refined_mags)[order_freq]


def _twm_frame(frame: np.ndarray, sr: int, fmin: float, fmax: float) -> float:
    """Two-way-mismatch spectral peak tracker for musical bass notes."""

    if not _valid_frame(frame):
        return float("nan")
    x = _prepare_frame(frame)
    n_fft = max(16384, _next_pow2(len(x) * 4))
    mag = np.abs(np.fft.rfft(x, n=n_fft)).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    nyquist = sr / 2.0
    limit_hz = min(nyquist, max(3500.0, fmax * 8.0))
    peak_freqs, peak_mags = _spectral_peaks(freqs, mag, fmin * 0.75, limit_hz)
    if len(peak_freqs) < 2:
        return float("nan")

    candidates = _candidate_frequencies(fmin, fmax, cents_step=10.0)
    if len(candidates) == 0:
        return float("nan")

    amp_weights = np.sqrt(peak_mags / (np.max(peak_mags) + 1e-12))
    amp_weights = amp_weights / (np.sum(amp_weights) + 1e-12)

    def score_candidate(f0: float) -> float:
        max_h = min(24, int(limit_hz // f0))
        if max_h < 2:
            return float("inf")
        harmonics = f0 * np.arange(1, max_h + 1, dtype=np.float64)
        harmonic_weights = 1.0 / np.sqrt(np.arange(1, max_h + 1, dtype=np.float64))

        # Predicted-to-measured mismatch: every expected harmonic should land
        # near a measured peak, otherwise subharmonic candidates are penalized.
        distances = np.abs(harmonics[:, None] - peak_freqs[None, :])
        nearest_idx = np.argmin(distances, axis=1)
        nearest_freqs = peak_freqs[nearest_idx]
        nearest_amp = peak_mags[nearest_idx] / (np.max(peak_mags) + 1e-12)
        cents_distance = np.abs(1200.0 * np.log2(np.maximum(nearest_freqs, 1e-9) / harmonics))
        p2m = np.sum(harmonic_weights * np.minimum(cents_distance / 45.0, 1.0) * (1.25 - 0.25 * nearest_amp))
        p2m /= np.sum(harmonic_weights)

        # Measured-to-predicted mismatch: strong observed peaks should be
        # explainable as harmonics of the candidate.
        harmonic_numbers = np.clip(np.rint(peak_freqs / f0), 1, max_h)
        predicted = harmonic_numbers * f0
        measured_cents = np.abs(1200.0 * np.log2(peak_freqs / np.maximum(predicted, 1e-9)))
        m2p = np.sum(amp_weights * np.minimum(measured_cents / 45.0, 1.0))

        fundamental_mag = float(np.interp(f0, freqs, mag)) / (float(np.max(mag)) + 1e-12)
        # Mild low-frequency prior prevents spurious subharmonic choices when
        # f0/2 also explains many even harmonics.
        low_candidate_penalty = 0.01 * math.log2(max(fmax / f0, 1.0))
        return p2m + 0.65 * m2p + low_candidate_penalty - 0.018 * math.sqrt(max(0.0, fundamental_mag))

    scores = np.asarray([score_candidate(float(f0)) for f0 in candidates], dtype=np.float64)
    if not np.any(np.isfinite(scores)):
        return float("nan")
    best_index = int(np.nanargmin(scores))
    best_score = float(scores[best_index])
    best_f0 = float(candidates[best_index])

    # If an octave above the selected candidate has a clearly better mismatch,
    # prefer it; a loose threshold creates octave-up errors on real bass notes.
    corrected_f0 = best_f0
    corrected_score = best_score
    for multiplier in (2.0, 4.0):
        candidate = best_f0 * multiplier
        if candidate > fmax:
            continue
        candidate_score = score_candidate(candidate)
        if candidate_score <= corrected_score * 0.82:
            corrected_f0 = candidate
            corrected_score = candidate_score

    return corrected_f0 if math.isfinite(corrected_f0) else float("nan")


def twm(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 8192,
    hop_length: int = 1024,
) -> np.ndarray:
    return _framewise(
        y,
        sr,
        _twm_frame,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def librosa_yin(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    import librosa

    f0 = librosa.yin(
        np.asarray(y, dtype=np.float32),
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    return np.asarray(f0, dtype=np.float32)


def librosa_pyin(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    import librosa

    f0, voiced_flag, _ = librosa.pyin(
        np.asarray(y, dtype=np.float32),
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    f0 = np.asarray(f0, dtype=np.float32)
    f0[~np.asarray(voiced_flag, dtype=bool)] = np.nan
    return f0


def aubio_yinfft(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    import aubio

    pitch = aubio.pitch("yinfft", frame_length, hop_length, sr)
    pitch.set_unit("Hz")
    pitch.set_silence(-70)
    pitch.set_tolerance(0.8)
    frames = frame_audio(y, frame_length=hop_length, hop_length=hop_length)
    values: list[float] = []
    for frame in frames:
        estimate = float(pitch(np.asarray(frame, dtype=aubio.float_type))[0])
        if estimate < fmin or estimate > fmax:
            estimate = float("nan")
        values.append(estimate)
    return np.asarray(values, dtype=np.float32)


def _crepe_model(
    y: np.ndarray,
    sr: int,
    *,
    model_capacity: str,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    import crepe

    step_size_ms = max(1, int(round(1000.0 * hop_length / sr)))
    _, frequency, confidence, _ = crepe.predict(
        np.asarray(y, dtype=np.float32),
        sr,
        model_capacity=model_capacity,
        viterbi=True,
        step_size=step_size_ms,
        verbose=0,
    )
    f0 = np.asarray(frequency, dtype=np.float32)
    confidence = np.asarray(confidence, dtype=np.float32)
    f0[(confidence < 0.5) | (f0 < fmin) | (f0 > fmax)] = np.nan
    return f0


def crepe_tiny(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _crepe_model(
        y,
        sr,
        model_capacity="tiny",
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def crepe_small(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _crepe_model(
        y,
        sr,
        model_capacity="small",
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def crepe_full(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _crepe_model(
        y,
        sr,
        model_capacity="full",
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )


_BASIC_PITCH_MODEL = None
_SWIFT_F0_DETECTORS: dict[tuple[float, float], object] = {}
_PESTO_MODELS: dict[tuple[str, float, int], object] = {}


def _basic_pitch_model():
    global _BASIC_PITCH_MODEL
    if _BASIC_PITCH_MODEL is None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model

        _BASIC_PITCH_MODEL = Model(ICASSP_2022_MODEL_PATH)
    return _BASIC_PITCH_MODEL


def _basic_pitch_note(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float,
    fmax: float,
    onset_threshold: float,
    frame_threshold: float,
    minimum_note_length_ms: float,
) -> np.ndarray:
    from basic_pitch.inference import predict

    if len(y) == 0:
        return np.asarray([], dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="bass_pitch_basic_pitch_") as temp_dir:
        wav_path = Path(temp_dir) / "clip.wav"
        wavfile.write(str(wav_path), int(sr), np.asarray(y, dtype=np.float32))
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, note_events = predict(
                wav_path,
                model_or_model_path=_basic_pitch_model(),
                onset_threshold=onset_threshold,
                frame_threshold=frame_threshold,
                minimum_note_length=minimum_note_length_ms,
                minimum_frequency=fmin,
                maximum_frequency=fmax,
                melodia_trick=True,
            )

    candidates: list[tuple[float, int]] = []
    for start_s, end_s, midi, amplitude, _pitch_bends in note_events:
        duration_s = max(0.0, float(end_s) - float(start_s))
        frequency = midi_to_frequency(int(midi))
        if fmin <= frequency <= fmax:
            candidates.append((duration_s * max(0.0, float(amplitude)), int(midi)))
    if not candidates:
        return np.asarray([np.nan], dtype=np.float32)

    _, best_midi = max(candidates, key=lambda item: item[0])
    return np.asarray([midi_to_frequency(best_midi)], dtype=np.float32)


def basic_pitch(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _basic_pitch_note(
        y,
        sr,
        fmin=fmin,
        fmax=fmax,
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length_ms=127.7,
    )


def basic_pitch_bass(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    return _basic_pitch_note(
        y,
        sr,
        fmin=fmin,
        fmax=fmax,
        onset_threshold=0.25,
        frame_threshold=0.15,
        minimum_note_length_ms=50.0,
    )


def _swift_detector(fmin: float, fmax: float):
    from swift_f0 import SwiftF0

    model_fmin = float(getattr(SwiftF0, "MODEL_FMIN", 46.875))
    model_fmax = float(getattr(SwiftF0, "MODEL_FMAX", 2093.75))
    detector_fmin = max(float(fmin), model_fmin)
    detector_fmax = min(float(fmax), model_fmax)
    key = (detector_fmin, detector_fmax)
    if key not in _SWIFT_F0_DETECTORS:
        _SWIFT_F0_DETECTORS[key] = SwiftF0(fmin=detector_fmin, fmax=detector_fmax)
    return _SWIFT_F0_DETECTORS[key]


def swift_f0(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    detector = _swift_detector(fmin, fmax)
    result = detector.detect_from_array(np.asarray(y, dtype=np.float32), int(sr))
    f0 = np.asarray(result.pitch_hz, dtype=np.float32)
    confidence = np.asarray(result.confidence, dtype=np.float32)
    voiced = np.asarray(result.voicing, dtype=bool)
    f0[(~voiced) | (confidence < 0.35) | (f0 < fmin) | (f0 > fmax)] = np.nan
    return _align_f0_to_frames(f0, np.asarray(result.timestamps, dtype=np.float64), y, sr, frame_length, hop_length)


def _pesto_model(model_name: str, step_size_ms: float, sr: int):
    import pesto

    key = (model_name, float(step_size_ms), int(sr))
    if key not in _PESTO_MODELS:
        model = pesto.load_model(model_name, step_size_ms, sampling_rate=int(sr))
        model.eval()
        _PESTO_MODELS[key] = model
    return _PESTO_MODELS[key]


def pesto_f0(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int = 4096,
    hop_length: int = 1024,
) -> np.ndarray:
    import torch
    from pesto.core import _predict

    if len(y) == 0:
        return np.asarray([], dtype=np.float32)

    step_size_ms = max(1.0, 1000.0 * float(hop_length) / float(sr))
    model = _pesto_model("mir-1k_g7", step_size_ms, sr)
    y_for_model = np.asarray(y, dtype=np.float32)
    if len(y_for_model) <= 4096:
        y_for_model = np.pad(y_for_model, (0, 4097 - len(y_for_model))).astype(np.float32, copy=False)
    x = torch.from_numpy(y_for_model)
    with torch.inference_mode():
        timestamps, frequency, confidence, _ = _predict(x, int(sr), model, num_chunks=1, convert_to_freq=True)
    f0 = frequency.detach().cpu().numpy().astype(np.float32)
    conf = confidence.detach().cpu().numpy().astype(np.float32)
    f0[(conf < 0.05) | (f0 < fmin) | (f0 > fmax)] = np.nan
    timestamps_s = timestamps.detach().cpu().numpy().astype(np.float64) / 1000.0
    return _align_f0_to_frames(f0, timestamps_s, y, sr, frame_length, hop_length)


CORE_ALGORITHMS: dict[str, PitchAlgorithm] = {
    "fft_peak": PitchAlgorithm(
        "fft_peak",
        fft_peak,
        "Windowed FFT peak inside the bass range. Fast baseline; octave errors still map to same pitch class.",
    ),
    "fft_ipdft": PitchAlgorithm(
        "fft_ipdft",
        fft_ipdft,
        "Windowed FFT peak with two-point interpolated DFT frequency refinement.",
    ),
    "fft_i3pdft": PitchAlgorithm(
        "fft_i3pdft",
        fft_i3pdft,
        "Windowed FFT peak with three-point interpolated DFT frequency refinement.",
    ),
    "hps": PitchAlgorithm(
        "hps",
        harmonic_product_spectrum,
        "Harmonic Product Spectrum; useful when bass fundamentals are weak but harmonics are present.",
    ),
    "hps_ipdft": PitchAlgorithm(
        "hps_ipdft",
        hps_ipdft,
        "Harmonic Product Spectrum with experimental two-point IpDFT peak refinement.",
    ),
    "hps_i3pdft": PitchAlgorithm(
        "hps_i3pdft",
        hps_i3pdft,
        "Harmonic Product Spectrum with experimental three-point IpDFT peak refinement.",
    ),
    "bass_adf": PitchAlgorithm(
        "bass_adf",
        bass_adf,
        "Bass-oriented absolute-difference period tracker inspired by low-latency electric-bass F0 estimation.",
    ),
    "swipe_prime": PitchAlgorithm(
        "swipe_prime",
        swipe_prime,
        "SWIPE'-style prime-harmonic spectral template matcher for weak-fundamental bass notes.",
    ),
    "twm": PitchAlgorithm(
        "twm",
        twm,
        "Two-way mismatch between observed spectral peaks and candidate harmonic templates.",
    ),
    "autocorrelation": PitchAlgorithm(
        "autocorrelation",
        autocorrelation,
        "Time-domain normalized autocorrelation period search over the bass range.",
    ),
    "yin": PitchAlgorithm(
        "yin",
        yin,
        "YIN-style cumulative mean normalized difference detector for monophonic low notes.",
    ),
}

OPTIONAL_ALGORITHMS: dict[str, PitchAlgorithm] = {
    "librosa_yin": PitchAlgorithm(
        "librosa_yin",
        librosa_yin,
        "librosa implementation of YIN.",
        optional_dependency="librosa",
    ),
    "librosa_pyin": PitchAlgorithm(
        "librosa_pyin",
        librosa_pyin,
        "librosa implementation of probabilistic YIN with voicing decisions.",
        optional_dependency="librosa",
    ),
    "aubio_yinfft": PitchAlgorithm(
        "aubio_yinfft",
        aubio_yinfft,
        "aubio spectral YIN detector, commonly used for real-time pitch tracking.",
        optional_dependency="aubio",
    ),
    "crepe_tiny": PitchAlgorithm(
        "crepe_tiny",
        crepe_tiny,
        "CREPE neural pitch tracker using the tiny model.",
        optional_dependency="crepe",
    ),
    "crepe_small": PitchAlgorithm(
        "crepe_small",
        crepe_small,
        "CREPE neural pitch tracker using the small model.",
        optional_dependency="crepe",
    ),
    "crepe_full": PitchAlgorithm(
        "crepe_full",
        crepe_full,
        "CREPE neural pitch tracker using the full model.",
        optional_dependency="crepe",
    ),
    "basic_pitch": PitchAlgorithm(
        "basic_pitch",
        basic_pitch,
        "Spotify Basic Pitch note transcription model with default note thresholds.",
        optional_dependency="basic_pitch",
    ),
    "basic_pitch_bass": PitchAlgorithm(
        "basic_pitch_bass",
        basic_pitch_bass,
        "Spotify Basic Pitch with looser bass-note thresholds and frequency limits.",
        optional_dependency="basic_pitch",
    ),
    "swift_f0": PitchAlgorithm(
        "swift_f0",
        swift_f0,
        "SwiftF0 neural F0 detector. Model range starts at 46.875 Hz, above low E1.",
        optional_dependency="swift_f0",
    ),
    "pesto_f0": PitchAlgorithm(
        "pesto_f0",
        pesto_f0,
        "PESTO self-supervised neural F0 estimator using the bundled mir-1k_g7 checkpoint.",
        optional_dependency="pesto",
    ),
}

ALGORITHMS: dict[str, PitchAlgorithm] = {**CORE_ALGORITHMS, **OPTIONAL_ALGORITHMS}


def estimate_clip_pitch(
    y: np.ndarray,
    sr: int,
    algorithm: str,
    *,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int | None = None,
    hop_length: int = 1024,
    min_voiced_frames: int = 1,
) -> tuple[float, np.ndarray]:
    """Estimate one pitch for a note segment and return ``(median_f0, frame_f0s)``."""

    if algorithm not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm {algorithm!r}; choose from {', '.join(ALGORITHMS)}")

    kwargs = {"fmin": fmin, "fmax": fmax, "hop_length": hop_length}
    if frame_length is not None:
        kwargs["frame_length"] = frame_length

    f0s = ALGORITHMS[algorithm].detector(y, sr, **kwargs)
    voiced = np.asarray(f0s, dtype=np.float64)
    voiced = voiced[np.isfinite(voiced) & (voiced >= fmin) & (voiced <= fmax)]
    if len(voiced) < min_voiced_frames:
        return float("nan"), f0s
    return float(np.median(voiced)), f0s
