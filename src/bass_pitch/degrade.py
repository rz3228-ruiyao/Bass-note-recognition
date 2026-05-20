"""Audio degradations for approximating non-ideal bass capture chains."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt


LINE_IN_DEGRADATION_DESCRIPTIONS: dict[str, str] = {
    "clean": "Original line-in signal.",
    "sr_16k": "Downsample to 16 kHz, then let downstream code resample if needed.",
    "sr_8k": "Downsample to 8 kHz, close to a narrow voice-grade capture path.",
    "lowpass_1k": "Remove upper harmonics above 1 kHz.",
    "lowpass_500": "Severely remove upper harmonics above 500 Hz.",
    "highpass_80": "Roll off fundamentals below 80 Hz.",
    "highpass_120": "Strongly roll off E1/A1/D2 fundamentals below 120 Hz.",
    "bandpass_100_1500": "Telephone-ish line: bass fundamentals weakened and bright harmonics removed.",
    "hum_50hz": "Add strong 50 Hz mains hum plus a little second harmonic.",
    "hum_60hz": "Add strong 60 Hz mains hum plus a little second harmonic.",
    "single_coil_hum_50_snr50": "50 Hz single-coil hum at 50 dB SNR versus played-signal RMS.",
    "single_coil_hum_50_snr40": "50 Hz single-coil hum at 40 dB SNR versus played-signal RMS.",
    "single_coil_hum_50_snr30": "50 Hz single-coil hum at 30 dB SNR versus played-signal RMS.",
    "bad_ground_buzz_50_snr40": "50 Hz bad-ground buzz at 40 dB SNR versus played-signal RMS.",
    "bad_ground_buzz_50_snr30": "50 Hz bad-ground buzz at 30 dB SNR versus played-signal RMS.",
    "bad_ground_buzz_50_snr20": "50 Hz bad-ground buzz at 20 dB SNR versus played-signal RMS.",
    "noise_30db": "Add broadband noise at 30 dB SNR.",
    "noise_20db": "Add broadband noise at 20 dB SNR.",
    "noise_10db": "Add broadband noise at 10 dB SNR.",
    "soft_clip": "Overdrive into smooth saturation.",
    "hard_clip": "Overload into hard clipping.",
    "bitcrush_12bit": "Quantize to 12-bit resolution before writing audio.",
    "bitcrush_8bit": "Quantize to 8-bit resolution before writing audio.",
}


def line_in_degradation_profiles() -> list[str]:
    return list(LINE_IN_DEGRADATION_DESCRIPTIONS)


def _as_float32(y: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(y, dtype=np.float32))


def _peak_limit(y: np.ndarray, peak: float = 0.98) -> np.ndarray:
    x = _as_float32(y)
    max_abs = float(np.max(np.abs(x))) if len(x) else 0.0
    if max_abs > peak > 0.0:
        x = x * (peak / max_abs)
    return _as_float32(x)


def _rms(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(np.asarray(y, dtype=np.float32)))))


def _resample_to_sr(y: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return _as_float32(y)
    gcd = int(np.gcd(source_sr, target_sr))
    up = target_sr // gcd
    down = source_sr // gcd
    return _as_float32(resample_poly(y, up, down))


def _filter_band(
    y: np.ndarray,
    sr: int,
    *,
    highpass_hz: float | None = None,
    lowpass_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x

    nyquist = float(sr) * 0.5
    high = None if highpass_hz is None else float(highpass_hz) / nyquist
    low = None if lowpass_hz is None else float(lowpass_hz) / nyquist
    if high is not None:
        high = float(np.clip(high, 1e-5, 0.99))
    if low is not None:
        low = float(np.clip(low, 1e-5, 0.99))

    if high is not None and low is not None:
        if low <= high:
            low = min(0.99, high + 1e-5)
        sos = butter(order, [high, low], btype="bandpass", output="sos")
    elif high is not None:
        sos = butter(order, high, btype="highpass", output="sos")
    elif low is not None:
        sos = butter(order, low, btype="lowpass", output="sos")
    else:
        return x

    try:
        return _as_float32(sosfiltfilt(sos, x))
    except ValueError:
        return _as_float32(sosfilt(sos, x))


def _add_white_noise(y: np.ndarray, *, snr_db: float, seed: int) -> np.ndarray:
    x = _as_float32(y)
    rms = _rms(x)
    if rms <= 0.0:
        return x
    rng = np.random.default_rng(seed)
    noise_rms = rms / (10.0 ** (float(snr_db) / 20.0))
    return _peak_limit(x + rng.normal(0.0, noise_rms, size=len(x)).astype(np.float32))


def _add_hum(
    y: np.ndarray,
    sr: int,
    *,
    frequency_hz: float,
    relative_db: float = -18.0,
) -> np.ndarray:
    x = _as_float32(y)
    rms = _rms(x)
    if len(x) == 0 or rms <= 0.0:
        return x
    t = np.arange(len(x), dtype=np.float32) / float(sr)
    hum_rms = rms * (10.0 ** (float(relative_db) / 20.0))
    fundamental = np.sqrt(2.0) * hum_rms * np.sin(2.0 * np.pi * frequency_hz * t)
    second = 0.35 * np.sqrt(2.0) * hum_rms * np.sin(4.0 * np.pi * frequency_hz * t)
    return _peak_limit(x + fundamental.astype(np.float32) + second.astype(np.float32))


def _add_relative_noise(y: np.ndarray, noise: np.ndarray, *, relative_db: float) -> np.ndarray:
    x = _as_float32(y)
    n = _as_float32(noise)
    signal_rms = _rms(x)
    noise_rms = _rms(n)
    if len(x) == 0 or signal_rms <= 0.0 or noise_rms <= 0.0:
        return x
    target_noise_rms = signal_rms * (10.0 ** (float(relative_db) / 20.0))
    n = n * (target_noise_rms / noise_rms)
    return _peak_limit(x + n)


def _harmonic_hum_noise(
    sr: int,
    n_samples: int,
    *,
    frequency_hz: float,
    weights: dict[int, float],
    seed: int,
) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    noise = np.zeros(n_samples, dtype=np.float32)
    nyquist = 0.5 * float(sr)
    for harmonic, weight in sorted(weights.items()):
        freq = float(frequency_hz) * float(harmonic)
        if freq >= nyquist:
            continue
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        noise += float(weight) * np.sin(2.0 * np.pi * freq * t + phase).astype(np.float32)
    return _as_float32(noise)


def _add_single_coil_hum(
    y: np.ndarray,
    sr: int,
    *,
    frequency_hz: float,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    weights = {
        1: 1.0,
        2: 0.28,
        3: 0.18,
        4: 0.10,
        5: 0.07,
    }
    noise = _harmonic_hum_noise(sr, len(y), frequency_hz=frequency_hz, weights=weights, seed=seed)
    return _add_relative_noise(y, noise, relative_db=-float(snr_db))


def _add_bad_ground_buzz(
    y: np.ndarray,
    sr: int,
    *,
    frequency_hz: float,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x
    max_harmonic = min(40, int((0.5 * sr - 1.0) // float(frequency_hz)))
    weights = {harmonic: 1.0 / (harmonic**0.72) for harmonic in range(1, max_harmonic + 1)}
    buzz = _harmonic_hum_noise(sr, len(x), frequency_hz=frequency_hz, weights=weights, seed=seed + 991)
    t = np.arange(len(x), dtype=np.float32) / float(sr)
    modulation = 0.70 + 0.30 * np.sin(2.0 * np.pi * 1.7 * t + 0.4)
    buzz = buzz * modulation.astype(np.float32)

    rng = np.random.default_rng(seed + 1999)
    roughness = rng.normal(0.0, 1.0, size=len(x)).astype(np.float32)
    roughness = _filter_band(roughness, sr, highpass_hz=700.0, lowpass_hz=min(5000.0, 0.45 * sr), order=2)
    noise = buzz + 0.12 * roughness
    return _add_relative_noise(x, noise, relative_db=-float(snr_db))


def _soft_clip(y: np.ndarray, *, drive: float = 5.0) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x
    return _peak_limit(np.tanh(float(drive) * x) / np.tanh(float(drive)))


def _hard_clip(y: np.ndarray, *, drive: float = 5.0, limit: float = 0.65) -> np.ndarray:
    x = _as_float32(y)
    if len(x) == 0:
        return x
    limit = float(np.clip(limit, 1e-3, 1.0))
    return _as_float32(np.clip(float(drive) * x, -limit, limit) / limit)


def _bitcrush(y: np.ndarray, *, bits: int) -> np.ndarray:
    x = np.clip(_as_float32(y), -1.0, 1.0)
    levels = max(2, int(2**bits))
    quantized = np.round((x + 1.0) * (levels - 1) * 0.5) * (2.0 / (levels - 1)) - 1.0
    return _as_float32(quantized)


def apply_line_in_degradation(
    y: np.ndarray,
    sr: int,
    profile: str,
    *,
    seed: int = 17,
) -> tuple[int, np.ndarray]:
    """Apply a deterministic line-in degradation profile.

    The profiles are deliberately simple stress tests. They are not calibrated
    models of one specific interface, cable, or DI box, but they isolate common
    failure modes we care about for pitch/onset recognition.
    """

    profile = profile.strip().lower()
    x = _as_float32(y)
    if profile == "clean":
        return int(sr), x
    if profile == "sr_16k":
        return 16000, _resample_to_sr(x, sr, 16000)
    if profile == "sr_8k":
        return 8000, _resample_to_sr(x, sr, 8000)
    if profile == "lowpass_1k":
        return int(sr), _filter_band(x, sr, lowpass_hz=1000.0)
    if profile == "lowpass_500":
        return int(sr), _filter_band(x, sr, lowpass_hz=500.0)
    if profile == "highpass_80":
        return int(sr), _filter_band(x, sr, highpass_hz=80.0)
    if profile == "highpass_120":
        return int(sr), _filter_band(x, sr, highpass_hz=120.0)
    if profile == "bandpass_100_1500":
        return int(sr), _filter_band(x, sr, highpass_hz=100.0, lowpass_hz=1500.0)
    if profile == "hum_50hz":
        return int(sr), _add_hum(x, sr, frequency_hz=50.0)
    if profile == "hum_60hz":
        return int(sr), _add_hum(x, sr, frequency_hz=60.0)
    if profile == "single_coil_hum_50_snr50":
        return int(sr), _add_single_coil_hum(x, sr, frequency_hz=50.0, snr_db=50.0, seed=seed)
    if profile == "single_coil_hum_50_snr40":
        return int(sr), _add_single_coil_hum(x, sr, frequency_hz=50.0, snr_db=40.0, seed=seed)
    if profile == "single_coil_hum_50_snr30":
        return int(sr), _add_single_coil_hum(x, sr, frequency_hz=50.0, snr_db=30.0, seed=seed)
    if profile == "bad_ground_buzz_50_snr40":
        return int(sr), _add_bad_ground_buzz(x, sr, frequency_hz=50.0, snr_db=40.0, seed=seed)
    if profile == "bad_ground_buzz_50_snr30":
        return int(sr), _add_bad_ground_buzz(x, sr, frequency_hz=50.0, snr_db=30.0, seed=seed)
    if profile == "bad_ground_buzz_50_snr20":
        return int(sr), _add_bad_ground_buzz(x, sr, frequency_hz=50.0, snr_db=20.0, seed=seed)
    if profile == "noise_30db":
        return int(sr), _add_white_noise(x, snr_db=30.0, seed=seed)
    if profile == "noise_20db":
        return int(sr), _add_white_noise(x, snr_db=20.0, seed=seed)
    if profile == "noise_10db":
        return int(sr), _add_white_noise(x, snr_db=10.0, seed=seed)
    if profile == "soft_clip":
        return int(sr), _soft_clip(x)
    if profile == "hard_clip":
        return int(sr), _hard_clip(x)
    if profile == "bitcrush_12bit":
        return int(sr), _bitcrush(x, bits=12)
    if profile == "bitcrush_8bit":
        return int(sr), _bitcrush(x, bits=8)
    raise ValueError(
        f"Unsupported line-in degradation {profile!r}; choose from {', '.join(line_in_degradation_profiles())}."
    )


def simulate_phone_amp_capture(
    y: np.ndarray,
    sr: int,
    *,
    highpass_hz: float = 120.0,
    lowpass_hz: float = 4500.0,
    noise_db: float = -42.0,
    compression: float = 1.8,
    seed: int = 17,
) -> np.ndarray:
    """Approximate a bass amp recorded through a phone microphone.

    The model is intentionally simple and deterministic: low-frequency rolloff,
    high-frequency bandwidth limit, mild static compression/saturation and a
    small amount of broadband noise. It is a stress test, not a calibrated
    replacement for real phone recordings.
    """

    x = np.asarray(y, dtype=np.float32)
    if len(x) == 0:
        return x

    nyquist = sr * 0.5
    highpass = min(max(highpass_hz / nyquist, 1e-5), 0.99)
    lowpass = min(max(lowpass_hz / nyquist, highpass + 1e-5), 0.99)
    sos = butter(3, [highpass, lowpass], btype="bandpass", output="sos")
    out = sosfiltfilt(sos, x).astype(np.float32)

    # Small speakers and phone capture tend to flatten peaks; this also makes
    # the simulated signal less friendly to simple energy thresholds.
    if compression > 0:
        out = np.tanh(compression * out) / np.tanh(compression)

    rms = float(np.sqrt(np.mean(np.square(out)))) if len(out) else 0.0
    if rms > 0 and noise_db < 0:
        rng = np.random.default_rng(seed)
        noise_rms = rms * (10.0 ** (noise_db / 20.0))
        out = out + rng.normal(0.0, noise_rms, size=len(out)).astype(np.float32)

    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 1.0:
        out = out / peak
    return np.ascontiguousarray(out, dtype=np.float32)
