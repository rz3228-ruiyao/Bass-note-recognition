from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import maximum_filter1d

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import frame_audio, read_audio, rms_energy
from bass_pitch.benchmark import ManifestItem, load_manifest, write_csv, write_json
from bass_pitch.continuous import frame_times
from bass_pitch.degrade import simulate_phone_amp_capture


@dataclass(frozen=True)
class OnsetCandidate:
    audio_path: Path
    time_s: float
    score: float


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def split_for_item(item: ManifestItem) -> str:
    metadata = item.metadata or {}
    track = metadata.get("track") or item.audio_path.stem
    try:
        track_id = int(str(track))
    except ValueError:
        track_id = sum(ord(ch) for ch in str(track))
    return "test" if track_id % 5 == 0 else "train"


def _normalize_novelty(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(0.0, values)
    scale = float(np.percentile(values, 99.0)) if len(values) else 0.0
    if scale <= 1e-12:
        scale = float(np.max(values)) if len(values) else 0.0
    if scale <= 1e-12:
        return np.zeros_like(values)
    return values / scale


def stft_features(
    y: np.ndarray,
    sr: int,
    *,
    frame_length: int,
    hop_length: int,
    fmin: float,
    fmax: float,
) -> dict[str, np.ndarray]:
    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length).astype(np.float64, copy=False)
    if len(frames) == 0:
        return {
            "frames": frames,
            "mag": np.zeros((0, 0), dtype=np.float64),
            "phase": np.zeros((0, 0), dtype=np.float64),
            "mag_full": np.zeros((0, 0), dtype=np.float64),
            "phase_full": np.zeros((0, 0), dtype=np.float64),
            "freqs": np.zeros(0, dtype=np.float64),
            "freqs_full": np.zeros(0, dtype=np.float64),
            "energy": np.zeros(0, dtype=np.float64),
            "starts": np.zeros(0, dtype=np.float64),
        }
    windowed = frames * np.hanning(frame_length)
    spectrum = np.fft.rfft(windowed, axis=1)
    mag_all = np.abs(spectrum)
    phase_all = np.angle(spectrum)
    freqs_all = np.fft.rfftfreq(frame_length, 1.0 / float(sr))
    mask = (freqs_all >= fmin) & (freqs_all <= min(fmax, freqs_all[-1]))
    starts, _ = frame_times(len(frames), sr, frame_length, hop_length)
    return {
        "frames": frames,
        "mag": mag_all[:, mask],
        "phase": phase_all[:, mask],
        "mag_full": mag_all,
        "phase_full": phase_all,
        "freqs_full": freqs_all,
        "freqs": freqs_all[mask],
        "energy": np.asarray(rms_energy(frames), dtype=np.float64),
        "starts": starts,
    }


def novelty_energy_rise(features: dict[str, np.ndarray], sr: int, hop_length: int) -> np.ndarray:
    energy = np.asarray(features["energy"], dtype=np.float64)
    if len(energy) == 0:
        return energy
    energy = energy / max(float(np.max(energy)), 1e-12)
    energy = moving_average(energy, max(1, int(round(0.025 * sr / hop_length))))
    log_energy = np.log1p(80.0 * energy)
    lag = max(1, int(round(0.04 * sr / hop_length)))
    previous = np.concatenate([np.full(lag, log_energy[0]), log_energy[:-lag]])
    return _normalize_novelty(moving_average(np.maximum(0.0, log_energy - previous), 2))


def novelty_spectral_flux(features: dict[str, np.ndarray], sr: int, hop_length: int) -> np.ndarray:
    mag = np.asarray(features["mag"], dtype=np.float64)
    if len(mag) == 0:
        return np.zeros(0, dtype=np.float64)
    log_mag = np.log1p(1000.0 * mag)
    flux = np.zeros(len(log_mag), dtype=np.float64)
    flux[1:] = np.mean(np.maximum(0.0, np.diff(log_mag, axis=0)), axis=1)
    return _normalize_novelty(moving_average(flux, 2))


def novelty_hfc(features: dict[str, np.ndarray], sr: int, hop_length: int) -> np.ndarray:
    mag = np.asarray(features["mag"], dtype=np.float64)
    freqs = np.asarray(features["freqs"], dtype=np.float64)
    if len(mag) == 0 or len(freqs) == 0:
        return np.zeros(0, dtype=np.float64)
    weights = freqs / max(float(freqs[-1]), 1.0)
    hfc = np.sum((mag**2) * weights[None, :], axis=1)
    hfc = np.log1p(hfc)
    novelty = np.zeros(len(hfc), dtype=np.float64)
    novelty[1:] = np.maximum(0.0, np.diff(hfc))
    return _normalize_novelty(moving_average(novelty, 2))


def novelty_complex_domain(features: dict[str, np.ndarray], sr: int, hop_length: int) -> np.ndarray:
    mag = np.asarray(features["mag"], dtype=np.float64)
    phase = np.asarray(features["phase"], dtype=np.float64)
    if len(mag) < 3:
        return np.zeros(len(mag), dtype=np.float64)
    novelty = np.zeros(len(mag), dtype=np.float64)
    current = mag[2:] * np.exp(1j * phase[2:])
    predicted = mag[1:-1] * np.exp(1j * (2.0 * phase[1:-1] - phase[:-2]))
    novelty[2:] = np.mean(np.abs(current - predicted), axis=1)
    return _normalize_novelty(moving_average(np.log1p(novelty), 2))


def _mel_log_power(mag_full: np.ndarray, sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    try:
        import librosa
    except ImportError as exc:
        raise ImportError("SuperFlux/multiband onset benchmark needs librosa.") from exc
    if len(mag_full) == 0:
        return np.zeros((0, n_mels), dtype=np.float64)
    mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel = mel[:, : mag_full.shape[1]]
    power = np.maximum(0.0, mag_full) ** 2
    mel_power = power @ mel.T
    return np.log1p(1000.0 * mel_power)


def novelty_superflux(features: dict[str, np.ndarray], sr: int, hop_length: int, frame_length: int) -> np.ndarray:
    mag = np.asarray(features["mag_full"], dtype=np.float64)
    if len(mag) == 0:
        return np.zeros(0, dtype=np.float64)
    mel_log = _mel_log_power(mag, sr, frame_length, n_mels=96, fmin=35.0, fmax=5000.0)
    lag = 2
    max_size = 3
    novelty = np.zeros(len(mel_log), dtype=np.float64)
    if len(mel_log) > lag:
        reference = maximum_filter1d(mel_log[:-lag], size=max_size, axis=1, mode="nearest")
        novelty[lag:] = np.mean(np.maximum(0.0, mel_log[lag:] - reference), axis=1)
    return _normalize_novelty(moving_average(novelty, 2))


def novelty_multiband_flux(features: dict[str, np.ndarray], sr: int, hop_length: int, frame_length: int) -> np.ndarray:
    mag = np.asarray(features["mag_full"], dtype=np.float64)
    if len(mag) == 0:
        return np.zeros(0, dtype=np.float64)
    mel_log = _mel_log_power(mag, sr, frame_length, n_mels=96, fmin=35.0, fmax=5000.0)
    diff = np.zeros_like(mel_log)
    diff[1:] = np.maximum(0.0, np.diff(mel_log, axis=0))
    bands = np.array_split(np.arange(mel_log.shape[1]), 6)
    band_flux = []
    for band in bands:
        if len(band):
            band_flux.append(np.mean(diff[:, band], axis=1))
    if not band_flux:
        return np.zeros(len(mel_log), dtype=np.float64)
    novelty = np.max(np.vstack(band_flux), axis=0)
    return _normalize_novelty(moving_average(novelty, 2))


def novelty_librosa_flux(y: np.ndarray, sr: int, *, frame_length: int, hop_length: int) -> np.ndarray:
    try:
        import librosa
    except ImportError as exc:
        raise ImportError("librosa_flux benchmark needs librosa.") from exc
    onset = librosa.onset.onset_strength(
        y=np.asarray(y, dtype=np.float32),
        sr=sr,
        n_fft=frame_length,
        hop_length=hop_length,
        aggregate=np.mean,
        center=False,
        max_size=1,
    )
    return _normalize_novelty(moving_average(np.asarray(onset, dtype=np.float64), 2))


def compute_novelty(
    algorithm: str,
    y: np.ndarray,
    sr: int,
    *,
    frame_length: int,
    hop_length: int,
    fmin: float,
    fmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    features = stft_features(y, sr, frame_length=frame_length, hop_length=hop_length, fmin=fmin, fmax=fmax)
    starts = np.asarray(features["starts"], dtype=np.float64)
    if algorithm == "energy_rise":
        novelty = novelty_energy_rise(features, sr, hop_length)
    elif algorithm == "spectral_flux":
        novelty = novelty_spectral_flux(features, sr, hop_length)
    elif algorithm == "energy_flux_max":
        novelty = np.maximum(novelty_energy_rise(features, sr, hop_length), novelty_spectral_flux(features, sr, hop_length))
        novelty = _normalize_novelty(novelty)
    elif algorithm == "energy_hfc_max":
        novelty = np.maximum(novelty_energy_rise(features, sr, hop_length), novelty_hfc(features, sr, hop_length))
        novelty = _normalize_novelty(novelty)
    elif algorithm == "hfc":
        novelty = novelty_hfc(features, sr, hop_length)
    elif algorithm == "complex_domain":
        novelty = novelty_complex_domain(features, sr, hop_length)
    elif algorithm == "superflux":
        novelty = novelty_superflux(features, sr, hop_length, frame_length)
    elif algorithm == "multiband_flux":
        novelty = novelty_multiband_flux(features, sr, hop_length, frame_length)
    elif algorithm == "librosa_flux":
        novelty = novelty_librosa_flux(y, sr, frame_length=frame_length, hop_length=hop_length)
        starts = starts[: len(novelty)]
    else:
        raise KeyError(f"Unknown onset algorithm {algorithm!r}.")
    n = min(len(starts), len(novelty))
    return starts[:n], novelty[:n]


def peak_candidates(
    times: np.ndarray,
    novelty: np.ndarray,
    *,
    min_separation_s: float,
    include_first: bool,
    audio_duration_s: float,
    peak_pick_mode: str = "chronological",
) -> list[tuple[float, float]]:
    if len(times) == 0 or len(novelty) == 0:
        return []
    min_sep_frames = max(1, int(round(min_separation_s / max(float(np.median(np.diff(times))) if len(times) > 1 else min_separation_s, 1e-9))))
    if peak_pick_mode == "chronological":
        peaks: list[tuple[int, float]] = []
        if include_first:
            first_window = max(1, min(len(novelty), min_sep_frames))
            peaks.append((0, float(np.max(novelty[:first_window]))))
        last_peak = peaks[-1][0] if peaks else -10**9
        for index in range(1, len(novelty) - 1):
            if index - last_peak < min_sep_frames:
                continue
            if novelty[index] >= novelty[index - 1] and novelty[index] > novelty[index + 1]:
                peaks.append((index, float(novelty[index])))
                last_peak = index
    elif peak_pick_mode == "score_nms":
        all_peaks: list[tuple[int, float]] = []
        if include_first:
            first_window = max(1, min(len(novelty), min_sep_frames))
            all_peaks.append((0, float(np.max(novelty[:first_window]))))
        for index in range(1, len(novelty) - 1):
            if novelty[index] >= novelty[index - 1] and novelty[index] > novelty[index + 1]:
                all_peaks.append((index, float(novelty[index])))
        peaks = []
        for index, score in sorted(all_peaks, key=lambda row: (-row[1], row[0])):
            if all(abs(index - accepted_index) >= min_sep_frames for accepted_index, _ in peaks):
                peaks.append((index, score))
        peaks.sort(key=lambda row: row[0])
    else:
        raise KeyError(f"Unknown peak pick mode {peak_pick_mode!r}.")
    return [(max(0.0, min(audio_duration_s, float(times[index]))), score) for index, score in peaks]


def predictions_at_threshold(candidates_by_audio: dict[Path, list[OnsetCandidate]], threshold: float) -> dict[Path, list[float]]:
    return {
        path: [candidate.time_s for candidate in candidates if candidate.score >= threshold]
        for path, candidates in candidates_by_audio.items()
    }


def match_onsets(gold_times: list[float], predicted_times: list[float], tolerance_s: float) -> tuple[int, int, int, list[float]]:
    unmatched = set(range(len(predicted_times)))
    matched_errors: list[float] = []
    matched = 0
    for gold in sorted(gold_times):
        best_index = None
        best_error = float("inf")
        for pred_index in list(unmatched):
            error = float(predicted_times[pred_index]) - float(gold)
            abs_error = abs(error)
            if abs_error <= tolerance_s and abs_error < best_error:
                best_error = abs_error
                best_index = pred_index
        if best_index is None:
            continue
        unmatched.remove(best_index)
        matched += 1
        matched_errors.append(float(predicted_times[best_index]) - float(gold))
    false_negatives = max(0, len(gold_times) - matched)
    false_positives = len(unmatched)
    return matched, false_positives, false_negatives, matched_errors


def evaluate_predictions(
    items: list[tuple[int, ManifestItem]],
    predictions: dict[Path, list[float]],
    *,
    tolerance_s: float,
) -> dict[str, object]:
    gold_by_audio: dict[Path, list[float]] = {}
    for _, item in items:
        if item.start_s is not None:
            gold_by_audio.setdefault(item.audio_path, []).append(float(item.start_s))
    tp = fp = fn = 0
    errors: list[float] = []
    for path, gold_times in gold_by_audio.items():
        matched, local_fp, local_fn, local_errors = match_onsets(gold_times, predictions.get(path, []), tolerance_s)
        tp += matched
        fp += local_fp
        fn += local_fn
        errors.extend(local_errors)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold_onsets": tp + fn,
        "predicted_onsets": tp + fp,
        "matched_onsets": tp,
        "false_positive_onsets": fp,
        "false_negative_onsets": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "median_error_ms": 1000.0 * float(np.median(errors)) if errors else None,
        "median_abs_error_ms": 1000.0 * float(np.median(np.abs(errors))) if errors else None,
    }


def best_threshold(
    candidates_by_audio: dict[Path, list[OnsetCandidate]],
    train_items: list[tuple[int, ManifestItem]],
    *,
    tolerance_s: float,
) -> float:
    scores = sorted({float(candidate.score) for candidates in candidates_by_audio.values() for candidate in candidates})
    if not scores:
        return float("inf")
    thresholds = [scores[0] - 1e-6]
    if len(scores) > 1:
        thresholds.extend((left + right) * 0.5 for left, right in zip(scores, scores[1:]))
    thresholds.append(scores[-1] + 1e-6)
    best = thresholds[0]
    best_key = (-1.0, -1.0, -1.0)
    for threshold in thresholds:
        metrics = evaluate_predictions(train_items, predictions_at_threshold(candidates_by_audio, threshold), tolerance_s=tolerance_s)
        key = (float(metrics["f1"]), float(metrics["recall"]), float(metrics["precision"]))
        if key > best_key:
            best_key = key
            best = threshold
    return float(best)


def by_expression_rows(
    items: list[tuple[int, ManifestItem]],
    predictions: dict[Path, list[float]],
    *,
    algorithm: str,
    threshold: float,
    tolerance_s: float,
) -> list[dict[str, object]]:
    by_expr: dict[str, list[tuple[int, ManifestItem]]] = {}
    for item in items:
        expr = (item[1].metadata or {}).get("expression_style", "")
        by_expr.setdefault(expr, []).append(item)
    rows: list[dict[str, object]] = []
    for expr, expr_items in sorted(by_expr.items()):
        gold_by_audio: dict[Path, list[float]] = {}
        for _, item in expr_items:
            if item.start_s is not None:
                gold_by_audio.setdefault(item.audio_path, []).append(float(item.start_s))
        matched = 0
        false_negatives = 0
        errors: list[float] = []
        for path, gold_times in gold_by_audio.items():
            local_matched, _, local_fn, local_errors = match_onsets(
                gold_times,
                predictions.get(path, []),
                tolerance_s,
            )
            matched += local_matched
            false_negatives += local_fn
            errors.extend(local_errors)
        gold_count = matched + false_negatives
        rows.append(
            {
                "algorithm": algorithm,
                "threshold": threshold,
                "expression_style": expr,
                "gold_onsets": gold_count,
                "matched_onsets": matched,
                "false_negative_onsets": false_negatives,
                "recall": matched / gold_count if gold_count else 0.0,
                "median_error_ms": 1000.0 * float(np.median(errors)) if errors else None,
                "median_abs_error_ms": 1000.0 * float(np.median(np.abs(errors))) if errors else None,
            }
        )
    return rows


def format_summary(rows: list[dict[str, object]]) -> str:
    headers = ["algorithm", "pick", "split", "gold", "pred", "precision", "recall", "f1", "abs_err_ms", "threshold", "rt"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in rows:
        if row["split"] != "test":
            continue
        lines.append(
            " | ".join(
                [
                    str(row["algorithm"]),
                    str(row.get("peak_pick_mode", "")),
                    str(row["split"]),
                    str(row["gold_onsets"]),
                    str(row["predicted_onsets"]),
                    f"{100.0 * float(row['precision']):.2f}%",
                    f"{100.0 * float(row['recall']):.2f}%",
                    f"{100.0 * float(row['f1']):.2f}%",
                    "" if row["median_abs_error_ms"] is None else f"{float(row['median_abs_error_ms']):.1f}",
                    f"{float(row['threshold']):.3f}",
                    "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
                ]
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark onset detection algorithms on annotated bass recordings.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument(
        "--algorithms",
        default="energy_rise,energy_flux_max,energy_hfc_max,spectral_flux,hfc,complex_domain,superflux,multiband_flux,librosa_flux",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--degradation", choices=["none", "phone_amp"], default="none")
    parser.add_argument("--frame-length", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=128)
    parser.add_argument("--fmin", type=float, default=35.0)
    parser.add_argument("--fmax", type=float, default=5000.0)
    parser.add_argument("--tolerance-s", type=float, default=0.05)
    parser.add_argument("--min-separation-s", type=float, default=0.08)
    parser.add_argument("--include-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--peak-pick-mode", choices=["chronological", "score_nms"], default="chronological")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = [name.strip() for name in args.algorithms.split(",") if name.strip()]
    items = [item for item in load_manifest(args.manifest, dataset_root=args.dataset_root) if item.start_s is not None]
    if args.limit is not None:
        items = items[: args.limit]
    indexed_items = list(enumerate(items))
    train_items = [(index, item) for index, item in indexed_items if split_for_item(item) == "train"]
    test_items = [(index, item) for index, item in indexed_items if split_for_item(item) == "test"]

    by_audio: dict[Path, list[ManifestItem]] = {}
    for item in items:
        by_audio.setdefault(item.audio_path, []).append(item)

    summary_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    expression_rows: list[dict[str, object]] = []
    for algorithm in algorithms:
        candidates_by_audio: dict[Path, list[OnsetCandidate]] = {}
        total_elapsed = 0.0
        total_duration = 0.0
        for audio_path in sorted(by_audio):
            sr, y = read_audio(audio_path, target_sr=args.target_sr)
            if args.degradation == "phone_amp":
                y = simulate_phone_amp_capture(y, sr)
            elif args.degradation != "none":
                raise ValueError(f"Unsupported degradation {args.degradation!r}.")
            total_duration += len(y) / sr if sr else 0.0
            start = time.perf_counter()
            times, novelty = compute_novelty(
                algorithm,
                y,
                sr,
                frame_length=args.frame_length,
                hop_length=args.hop_length,
                fmin=args.fmin,
                fmax=args.fmax,
            )
            candidates = [
                OnsetCandidate(audio_path=audio_path, time_s=time_s, score=score)
                for time_s, score in peak_candidates(
                    times,
                    novelty,
                    min_separation_s=args.min_separation_s,
                    include_first=args.include_first,
                    audio_duration_s=len(y) / sr if sr else 0.0,
                    peak_pick_mode=args.peak_pick_mode,
                )
            ]
            total_elapsed += time.perf_counter() - start
            candidates_by_audio[audio_path] = candidates

        threshold = best_threshold(candidates_by_audio, train_items, tolerance_s=args.tolerance_s)
        predictions = predictions_at_threshold(candidates_by_audio, threshold)
        rt_factor = total_duration / total_elapsed if total_elapsed > 0.0 else None
        for split, split_items in (("train", train_items), ("test", test_items), ("all", indexed_items)):
            metrics = evaluate_predictions(split_items, predictions, tolerance_s=args.tolerance_s)
            summary_rows.append(
                {
                    "algorithm": algorithm,
                    "peak_pick_mode": args.peak_pick_mode,
                    "split": split,
                    "threshold": threshold,
                    "tolerance_s": args.tolerance_s,
                    "real_time_factor": rt_factor,
                    **metrics,
                }
            )
        expression_rows.extend(
            by_expression_rows(
                indexed_items,
                predictions,
                algorithm=algorithm,
                threshold=threshold,
                tolerance_s=args.tolerance_s,
            )
        )
        for audio_path, candidates in candidates_by_audio.items():
            for candidate in candidates:
                prediction_rows.append(
                    {
                        "algorithm": algorithm,
                        "peak_pick_mode": args.peak_pick_mode,
                        "audio_path": str(audio_path),
                        "time_s": candidate.time_s,
                        "score": candidate.score,
                        "accepted": candidate.score >= threshold,
                        "threshold": threshold,
                    }
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "onset_summary.csv", summary_rows)
    write_csv(args.out_dir / "onset_predictions.csv", prediction_rows)
    write_csv(args.out_dir / "onset_by_expression.csv", expression_rows)
    write_json(args.out_dir / "onset_summary.json", summary_rows)
    print(format_summary(summary_rows))
    print(f"\nWrote onset benchmark to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
