"""Audio loading and framing utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def read_audio(path: str | Path, target_sr: int | None = None, mono: bool = True) -> tuple[int, np.ndarray]:
    """Read audio as float32 in [-1, 1] when possible.

    WAV files use scipy. MP3/AIFF and other common formats can be decoded with
    the optional ``miniaudio`` package.
    """

    path = Path(path)
    if path.suffix.lower() != ".wav":
        return read_audio_miniaudio(path, target_sr=target_sr, mono=mono)

    sr, data = wavfile.read(str(path))
    y = np.asarray(data)
    if y.ndim > 1 and mono:
        y = y.astype(np.float32).mean(axis=1)
    else:
        y = y.astype(np.float32, copy=False)

    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = max(abs(info.min), abs(info.max))
        y = y / float(scale)

    if target_sr is not None and target_sr != sr:
        y = resample_to_sr(y, sr, target_sr)
        sr = target_sr

    return int(sr), np.ascontiguousarray(y, dtype=np.float32)


def read_audio_miniaudio(path: Path, target_sr: int | None = None, mono: bool = True) -> tuple[int, np.ndarray]:
    try:
        import miniaudio
    except ImportError as exc:
        raise ImportError(
            f"Reading {path.suffix} files needs the optional miniaudio dependency: "
            "python -m pip install miniaudio"
        ) from exc

    sr = int(target_sr or 44100)
    channels = 1 if mono else 2
    decoded = miniaudio.decode_file(
        str(path),
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=channels,
        sample_rate=sr,
    )
    y = np.asarray(decoded.samples, dtype=np.float32)
    if channels > 1:
        y = y.reshape(-1, channels)
        if mono:
            y = y.mean(axis=1)
    return sr, np.ascontiguousarray(y, dtype=np.float32)


def resample_to_sr(y: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return np.asarray(y, dtype=np.float32)
    gcd = np.gcd(source_sr, target_sr)
    up = target_sr // gcd
    down = source_sr // gcd
    return np.asarray(resample_poly(y, up, down), dtype=np.float32)


def slice_audio(y: np.ndarray, sr: int, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    start = 0 if start_s is None else max(0, int(round(start_s * sr)))
    end = len(y) if end_s is None else min(len(y), int(round(end_s * sr)))
    if end <= start:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(y[start:end], dtype=np.float32)


def trim_edges(y: np.ndarray, sr: int, edge_ms: float) -> np.ndarray:
    if edge_ms <= 0:
        return y
    edge = int(round(edge_ms * 0.001 * sr))
    if edge * 2 >= len(y):
        return y
    return y[edge:-edge]


def loop_stable_region(
    y: np.ndarray,
    sr: int,
    *,
    min_duration_s: float,
    stable_ratio: float = 0.55,
    crossfade_ms: float = 6.0,
) -> np.ndarray:
    """Lengthen a short note by looping its middle/stable region.

    This is a diagnostic preprocessing step for short monophonic notes. It
    avoids using attack/release-heavy edges and uses a short overlap-add
    crossfade so loop boundaries do not dominate pitch estimation.
    """

    y = np.asarray(y, dtype=np.float32)
    target_len = int(round(min_duration_s * sr))
    if target_len <= 0 or len(y) >= target_len or len(y) == 0:
        return y

    stable_ratio = float(np.clip(stable_ratio, 0.05, 1.0))
    stable_len = max(1, int(round(len(y) * stable_ratio)))
    start = max(0, (len(y) - stable_len) // 2)
    segment = np.asarray(y[start : start + stable_len], dtype=np.float32)
    if len(segment) == 0 or float(np.max(np.abs(segment))) < 1e-8:
        return y

    crossfade = int(round(crossfade_ms * 0.001 * sr))
    crossfade = max(0, min(crossfade, len(segment) // 3))
    if crossfade == 0:
        repeats = int(np.ceil(target_len / len(segment)))
        return np.tile(segment, repeats)[:target_len].astype(np.float32, copy=False)

    out = segment.copy()
    fade_in = np.linspace(0.0, 1.0, crossfade, endpoint=False, dtype=np.float32)
    fade_out = 1.0 - fade_in
    body = segment[crossfade:]
    while len(out) < target_len:
        if len(body) == 0:
            out = np.concatenate([out, segment])
            continue
        overlap = out[-crossfade:] * fade_out + segment[:crossfade] * fade_in
        out = np.concatenate([out[:-crossfade], overlap, body])
    return np.asarray(out[:target_len], dtype=np.float32)


def frame_audio(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Return overlapping frames with zero padding for short clips."""

    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive.")
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return np.zeros((0, frame_length), dtype=np.float32)
    if len(y) < frame_length:
        padded = np.zeros(frame_length, dtype=np.float32)
        padded[: len(y)] = y
        return padded.reshape(1, frame_length)

    n_frames = 1 + int(np.ceil((len(y) - frame_length) / hop_length))
    padded_len = (n_frames - 1) * hop_length + frame_length
    if padded_len > len(y):
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: len(y)] = y
        y = padded

    shape = (n_frames, frame_length)
    strides = (y.strides[0] * hop_length, y.strides[0])
    return np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides)


def rms_energy(frames: np.ndarray) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
