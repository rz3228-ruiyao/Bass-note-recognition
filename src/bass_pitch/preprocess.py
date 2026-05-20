"""Lightweight preprocessing chains for recognition, not audio restoration."""

from __future__ import annotations

import re

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, lfilter, sosfilt, sosfiltfilt


PREPROCESS_DESCRIPTIONS: dict[str, str] = {
    "none": "No preprocessing.",
    "dc": "Remove DC offset.",
    "hp20": "High-pass below 20 Hz.",
    "hp30": "High-pass below 30 Hz.",
    "notch50": "Very narrow 50 Hz notch.",
    "notch60": "Very narrow 60 Hz notch.",
    "notch50_60": "Very narrow 50 Hz and 60 Hz notches.",
    "auto_hum_notch": "Apply 50/60 Hz notch only when narrowband hum is detected.",
    "rms_norm": "Normalize RMS while leaving near-silent audio alone.",
    "clip_guard": "Peak-normalize and gently round clipped-looking waveforms.",
}


def _as_float32(y: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(y, dtype=np.float32))


def _safe_filter_sos(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(y) == 0:
        return _as_float32(y)
    try:
        return _as_float32(sosfiltfilt(sos, y))
    except ValueError:
        return _as_float32(sosfilt(sos, y))


def _safe_filter_ba(b: np.ndarray, a: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(y) == 0:
        return _as_float32(y)
    try:
        return _as_float32(filtfilt(b, a, y))
    except ValueError:
        return _as_float32(lfilter(b, a, y))


def remove_dc(y: np.ndarray) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x
    return _as_float32(x - float(np.mean(x)))


def highpass(y: np.ndarray, sr: int, cutoff_hz: float, *, order: int = 3) -> np.ndarray:
    x = _as_float32(y)
    nyquist = 0.5 * float(sr)
    cutoff = float(np.clip(float(cutoff_hz) / nyquist, 1e-5, 0.99))
    sos = butter(order, cutoff, btype="highpass", output="sos")
    return _safe_filter_sos(sos, x)


def notch(y: np.ndarray, sr: int, frequency_hz: float, *, q: float = 80.0) -> np.ndarray:
    x = _as_float32(y)
    nyquist = 0.5 * float(sr)
    w0 = float(frequency_hz) / nyquist
    if w0 <= 0.0 or w0 >= 1.0:
        return x
    b, a = iirnotch(w0=w0, Q=float(q))
    return _safe_filter_ba(b, a, x)


def _band_power(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> float:
    x = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return 0.0
    x = x - float(np.mean(x))
    x = x * np.hanning(len(x))
    n_fft = max(2048, 1 << (int(len(x) * 2) - 1).bit_length())
    spectrum = np.square(np.abs(np.fft.rfft(x, n=n_fft)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    mask = (freqs >= low_hz) & (freqs < high_hz)
    return float(np.sum(spectrum[mask]))


def auto_hum_notch(
    y: np.ndarray,
    sr: int,
    *,
    ratio_50: float = 0.4,
    ratio_60: float = 0.35,
) -> np.ndarray:
    x = _as_float32(y)
    low_power = _band_power(x, sr, 30.0, 180.0) + 1e-20
    if _band_power(x, sr, 48.0, 52.0) / low_power > ratio_50:
        x = notch(x, sr, 50.0)
    if _band_power(x, sr, 58.0, 62.0) / low_power > ratio_60:
        x = notch(x, sr, 60.0)
    return _as_float32(x)


def rms_normalize(y: np.ndarray, *, target_rms: float = 0.05, peak_limit: float = 0.98) -> np.ndarray:
    x = _as_float32(y)
    rms = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    if rms <= 1e-8:
        return x
    x = x * (float(target_rms) / rms)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > peak_limit > 0.0:
        x = x * (float(peak_limit) / peak)
    return _as_float32(x)


def clip_guard(y: np.ndarray, *, peak_target: float = 0.95) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-8:
        return x
    x = x * (float(peak_target) / peak) if peak > peak_target else x.copy()
    flat_fraction = float(np.mean(np.abs(x) > peak_target * 0.995))
    if flat_fraction > 0.002:
        drive = 0.85
        x = np.tanh(drive * x) / np.tanh(drive)
    return _as_float32(x)


def apply_preprocess_step(y: np.ndarray, sr: int, step: str) -> np.ndarray:
    step = step.strip().lower()
    if step in {"", "none", "raw"}:
        return _as_float32(y)
    if step == "dc":
        return remove_dc(y)
    match = re.fullmatch(r"hp(\d+(?:\.\d+)?)", step)
    if match:
        return highpass(y, sr, float(match.group(1)))
    if step == "notch50":
        return notch(y, sr, 50.0)
    if step == "notch60":
        return notch(y, sr, 60.0)
    if step == "notch50_60":
        return notch(notch(y, sr, 50.0), sr, 60.0)
    if step == "auto_hum_notch":
        return auto_hum_notch(y, sr)
    if step == "rms_norm":
        return rms_normalize(y)
    if step == "clip_guard":
        return clip_guard(y)
    raise ValueError(f"Unknown preprocessing step {step!r}.")


def parse_preprocess_chain(chain: str | None) -> list[str]:
    if chain is None:
        return []
    parts = [part.strip() for part in re.split(r"[+,]", chain) if part.strip()]
    if not parts or parts == ["none"]:
        return []
    return parts


def apply_preprocess_chain(y: np.ndarray, sr: int, chain: str | None) -> np.ndarray:
    out = _as_float32(y)
    for step in parse_preprocess_chain(chain):
        out = apply_preprocess_step(out, sr, step)
    return _as_float32(out)
