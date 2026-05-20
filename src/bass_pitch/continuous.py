"""Continuous-audio note tracking and end-to-end evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import math
from pathlib import Path
import time

import numpy as np

from .algorithms import ALGORITHMS
from .audio import frame_audio, read_audio, rms_energy
from .benchmark import ManifestItem
from .degrade import simulate_phone_amp_capture
from .notes import frequency_to_nearest_midi, midi_to_note_name


@dataclass(frozen=True)
class PredictedNote:
    audio_path: Path
    algorithm: str
    start_s: float
    end_s: float
    decision_time_s: float
    midi: int
    note: str
    confidence: float
    voiced_frames: int


@dataclass(frozen=True)
class MatchedNote:
    audio_path: Path
    algorithm: str
    target_start_s: float
    target_end_s: float
    target_midi: int
    target_note: str
    predicted_start_s: float | None
    predicted_end_s: float | None
    predicted_decision_time_s: float | None
    predicted_midi: int | None
    predicted_note: str
    onset_error_s: float | None
    decision_latency_s: float | None
    overlap_s: float
    exact_midi_correct: bool
    matched: bool


def _mode_int(values: list[int]) -> int | None:
    if not values:
        return None
    counts = Counter(values)
    return counts.most_common(1)[0][0]


def _smooth_midi_series(midi: np.ndarray, window_frames: int) -> np.ndarray:
    if window_frames <= 1 or len(midi) == 0:
        return midi.copy()
    radius = window_frames // 2
    out = np.full(len(midi), np.nan, dtype=np.float64)
    for index in range(len(midi)):
        start = max(0, index - radius)
        stop = min(len(midi), index + radius + 1)
        finite = [int(round(value)) for value in midi[start:stop] if np.isfinite(value)]
        mode = _mode_int(finite)
        if mode is not None and finite.count(mode) >= max(1, math.ceil(len(finite) * 0.5)):
            out[index] = mode
    return out


def _fill_short_gaps(midi: np.ndarray, max_gap_frames: int) -> np.ndarray:
    if max_gap_frames <= 0 or len(midi) == 0:
        return midi.copy()
    out = midi.copy()
    index = 0
    while index < len(out):
        if np.isfinite(out[index]):
            index += 1
            continue
        start = index
        while index < len(out) and not np.isfinite(out[index]):
            index += 1
        stop = index
        gap_len = stop - start
        if gap_len > max_gap_frames or start == 0 or stop >= len(out):
            continue
        left = out[start - 1]
        right = out[stop]
        if np.isfinite(left) and np.isfinite(right) and int(round(left)) == int(round(right)):
            out[start:stop] = left
    return out


def _remove_short_regions(midi: np.ndarray, min_note_frames: int) -> np.ndarray:
    if min_note_frames <= 1 or len(midi) == 0:
        return midi.copy()
    out = midi.copy()
    index = 0
    while index < len(out):
        if not np.isfinite(out[index]):
            index += 1
            continue
        start = index
        value = int(round(float(out[index])))
        while index < len(out) and np.isfinite(out[index]) and int(round(float(out[index]))) == value:
            index += 1
        if index - start < min_note_frames:
            out[start:index] = np.nan
    return out


def frame_times(n_frames: int, sr: int, frame_length: int, hop_length: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange(n_frames, dtype=np.float64) * float(hop_length) / float(sr)
    ends = starts + float(frame_length) / float(sr)
    return starts, ends


def track_notes(
    y: np.ndarray,
    sr: int,
    *,
    algorithm: str,
    audio_path: Path,
    fmin: float = 35.0,
    fmax: float = 900.0,
    frame_length: int = 4096,
    hop_length: int = 512,
    energy_threshold: float = 0.025,
    smooth_frames: int = 3,
    max_gap_s: float = 0.06,
    min_note_duration_s: float = 0.09,
) -> list[PredictedNote]:
    """Run one algorithm on a complete recording and emit note events."""

    if algorithm not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm {algorithm!r}.")

    f0s = ALGORITHMS[algorithm].detector(
        y,
        sr,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    energies = rms_energy(frames)
    n_frames = min(len(f0s), len(energies))
    f0s = np.asarray(f0s[:n_frames], dtype=np.float64)
    energies = np.asarray(energies[:n_frames], dtype=np.float64)
    if n_frames == 0:
        return []

    max_energy = float(np.max(energies)) if len(energies) else 0.0
    energy_norm = energies / max(max_energy, 1e-12)
    midi = np.full(n_frames, np.nan, dtype=np.float64)
    for index, f0 in enumerate(f0s):
        if np.isfinite(f0) and fmin <= f0 <= fmax and energy_norm[index] >= energy_threshold:
            midi[index] = frequency_to_nearest_midi(float(f0))

    midi = _smooth_midi_series(midi, smooth_frames)
    max_gap_frames = int(round(max_gap_s * sr / hop_length))
    midi = _fill_short_gaps(midi, max_gap_frames=max_gap_frames)
    min_note_frames = max(1, int(math.ceil(min_note_duration_s * sr / hop_length)))
    midi = _remove_short_regions(midi, min_note_frames=min_note_frames)

    starts, ends = frame_times(n_frames, sr, frame_length, hop_length)
    audio_duration_s = len(y) / sr if sr else 0.0
    notes: list[PredictedNote] = []
    index = 0
    while index < n_frames:
        if not np.isfinite(midi[index]):
            index += 1
            continue
        start = index
        value = int(round(float(midi[index])))
        raw_midis: list[int] = []
        region_energy: list[float] = []
        while index < n_frames and np.isfinite(midi[index]) and int(round(float(midi[index]))) == value:
            if np.isfinite(f0s[index]) and fmin <= float(f0s[index]) <= fmax:
                raw_midis.append(frequency_to_nearest_midi(float(f0s[index])))
            region_energy.append(float(energy_norm[index]))
            index += 1
        stop = index
        if stop - start < min_note_frames:
            continue
        mode = _mode_int(raw_midis) or value
        note_start = max(0.0, float(starts[start]))
        note_end = min(audio_duration_s, float(ends[stop - 1]))
        decision_frame = min(stop - 1, start + min_note_frames - 1)
        decision_time = min(audio_duration_s, float(ends[decision_frame]))
        notes.append(
            PredictedNote(
                audio_path=audio_path,
                algorithm=algorithm,
                start_s=note_start,
                end_s=note_end,
                decision_time_s=decision_time,
                midi=mode,
                note=midi_to_note_name(mode),
                confidence=float(np.median(region_energy)) if region_energy else 0.0,
                voiced_frames=stop - start,
            )
        )
    return notes


def _overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def match_predictions(
    gold: list[ManifestItem],
    predicted: list[PredictedNote],
    *,
    algorithm: str,
    onset_tolerance_s: float = 0.12,
    min_overlap_s: float = 0.03,
) -> list[MatchedNote]:
    """Greedily match predicted note events to gold events."""

    unmatched = set(range(len(predicted)))
    matches: list[MatchedNote] = []

    for item in sorted(gold, key=lambda row: (row.audio_path, row.start_s or 0.0)):
        if item.start_s is None or item.end_s is None or item.target_midi is None:
            continue
        best_index: int | None = None
        best_score = -float("inf")
        for pred_index in list(unmatched):
            pred = predicted[pred_index]
            if pred.audio_path != item.audio_path:
                continue
            onset_error = pred.start_s - item.start_s
            overlap = _overlap_seconds(item.start_s, item.end_s, pred.start_s, pred.end_s)
            if abs(onset_error) > onset_tolerance_s and overlap < min_overlap_s:
                continue
            score = overlap - 0.05 * abs(onset_error)
            if score > best_score:
                best_score = score
                best_index = pred_index

        if best_index is None:
            matches.append(
                MatchedNote(
                    audio_path=item.audio_path,
                    algorithm=algorithm,
                    target_start_s=float(item.start_s),
                    target_end_s=float(item.end_s),
                    target_midi=int(item.target_midi),
                    target_note=midi_to_note_name(item.target_midi),
                    predicted_start_s=None,
                    predicted_end_s=None,
                    predicted_decision_time_s=None,
                    predicted_midi=None,
                    predicted_note="",
                    onset_error_s=None,
                    decision_latency_s=None,
                    overlap_s=0.0,
                    exact_midi_correct=False,
                    matched=False,
                )
            )
            continue

        unmatched.remove(best_index)
        pred = predicted[best_index]
        onset_error = pred.start_s - item.start_s
        decision_latency = pred.decision_time_s - item.start_s
        matches.append(
            MatchedNote(
                audio_path=item.audio_path,
                algorithm=algorithm,
                target_start_s=float(item.start_s),
                target_end_s=float(item.end_s),
                target_midi=int(item.target_midi),
                target_note=midi_to_note_name(item.target_midi),
                predicted_start_s=pred.start_s,
                predicted_end_s=pred.end_s,
                predicted_decision_time_s=pred.decision_time_s,
                predicted_midi=pred.midi,
                predicted_note=pred.note,
                onset_error_s=onset_error,
                decision_latency_s=decision_latency,
                overlap_s=_overlap_seconds(item.start_s, item.end_s, pred.start_s, pred.end_s),
                exact_midi_correct=pred.midi == int(item.target_midi),
                matched=True,
            )
        )
    return matches


def run_continuous_benchmark(
    items: list[ManifestItem],
    algorithms: list[str],
    *,
    fmin: float = 35.0,
    fmax: float = 900.0,
    frame_length: int = 4096,
    hop_length: int = 512,
    target_sr: int | None = 22050,
    degradation: str = "none",
    energy_threshold: float = 0.025,
    smooth_frames: int = 3,
    max_gap_s: float = 0.06,
    min_note_duration_s: float = 0.09,
    onset_tolerance_s: float = 0.12,
    min_overlap_s: float = 0.03,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Run continuous pitch tracking for each audio file and summarize results."""

    by_audio: dict[Path, list[ManifestItem]] = {}
    for item in items:
        by_audio.setdefault(item.audio_path, []).append(item)

    prediction_rows: list[dict[str, object]] = []
    match_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for algorithm in algorithms:
        if algorithm not in ALGORITHMS:
            raise KeyError(f"Unknown algorithm {algorithm!r}.")

        all_predictions: list[PredictedNote] = []
        elapsed_by_audio: dict[Path, float] = {}
        duration_by_audio: dict[Path, float] = {}
        for audio_path in sorted(by_audio):
            sr, y = read_audio(audio_path, target_sr=target_sr)
            if degradation == "phone_amp":
                y = simulate_phone_amp_capture(y, sr)
            elif degradation != "none":
                raise ValueError(f"Unsupported degradation {degradation!r}; use 'none' or 'phone_amp'.")
            duration_by_audio[audio_path] = len(y) / sr if sr else 0.0
            start = time.perf_counter()
            notes = track_notes(
                y,
                sr,
                algorithm=algorithm,
                audio_path=audio_path,
                fmin=fmin,
                fmax=fmax,
                frame_length=frame_length,
                hop_length=hop_length,
                energy_threshold=energy_threshold,
                smooth_frames=smooth_frames,
                max_gap_s=max_gap_s,
                min_note_duration_s=min_note_duration_s,
            )
            elapsed_by_audio[audio_path] = time.perf_counter() - start
            all_predictions.extend(notes)

        for pred in all_predictions:
            prediction_rows.append(
                {
                    "algorithm": pred.algorithm,
                    "audio_path": str(pred.audio_path),
                    "start_s": pred.start_s,
                    "end_s": pred.end_s,
                    "decision_time_s": pred.decision_time_s,
                    "duration_s": pred.end_s - pred.start_s,
                    "predicted_midi": pred.midi,
                    "predicted_note": pred.note,
                    "confidence": pred.confidence,
                    "voiced_frames": pred.voiced_frames,
                }
            )

        gold_items = [item for rows in by_audio.values() for item in rows]
        matches = match_predictions(
            gold_items,
            all_predictions,
            algorithm=algorithm,
            onset_tolerance_s=onset_tolerance_s,
            min_overlap_s=min_overlap_s,
        )
        matched_count = sum(1 for row in matches if row.matched)
        exact_count = sum(1 for row in matches if row.exact_midi_correct)
        gold_count = len([item for item in gold_items if item.target_midi is not None and item.start_s is not None])
        predicted_count = len(all_predictions)
        false_positive_count = max(0, predicted_count - matched_count)
        onset_errors = [row.onset_error_s for row in matches if row.onset_error_s is not None]
        decision_latencies = [row.decision_latency_s for row in matches if row.decision_latency_s is not None]

        total_elapsed = sum(elapsed_by_audio.values())
        total_duration = sum(duration_by_audio.values())
        summary_rows.append(
            {
                "algorithm": algorithm,
                "gold_notes": gold_count,
                "predicted_notes": predicted_count,
                "matched_notes": matched_count,
                "false_positive_notes": false_positive_count,
                "note_recall": matched_count / gold_count if gold_count else 0.0,
                "note_precision": matched_count / predicted_count if predicted_count else 0.0,
                "matched_exact_midi_accuracy": exact_count / matched_count if matched_count else 0.0,
                "end_to_end_exact_midi_accuracy": exact_count / gold_count if gold_count else 0.0,
                "median_onset_error_ms": 1000.0 * float(np.median(onset_errors)) if onset_errors else None,
                "median_abs_onset_error_ms": 1000.0 * float(np.median(np.abs(onset_errors))) if onset_errors else None,
                "median_decision_latency_ms": 1000.0 * float(np.median(decision_latencies)) if decision_latencies else None,
                "mean_elapsed_ms_per_audio": 1000.0 * total_elapsed / len(by_audio) if by_audio else None,
                "real_time_factor": total_duration / total_elapsed if total_elapsed > 0 else None,
            }
        )

        for row in matches:
            match_rows.append(
                {
                    "algorithm": row.algorithm,
                    "audio_path": str(row.audio_path),
                    "target_start_s": row.target_start_s,
                    "target_end_s": row.target_end_s,
                    "target_midi": row.target_midi,
                    "target_note": row.target_note,
                    "predicted_start_s": row.predicted_start_s,
                    "predicted_end_s": row.predicted_end_s,
                    "predicted_decision_time_s": row.predicted_decision_time_s,
                    "predicted_midi": row.predicted_midi,
                    "predicted_note": row.predicted_note,
                    "onset_error_s": row.onset_error_s,
                    "decision_latency_s": row.decision_latency_s,
                    "overlap_s": row.overlap_s,
                    "matched": row.matched,
                    "exact_midi_correct": row.exact_midi_correct,
                }
            )

    return prediction_rows, match_rows, summary_rows


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_continuous_summary(summary: list[dict[str, object]]) -> str:
    headers = [
        "algorithm",
        "gold",
        "pred",
        "recall",
        "precision",
        "matched_exact",
        "e2e_exact",
        "onset_abs_ms",
        "latency_ms",
        "rt_factor",
    ]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in summary:
        lines.append(
            " | ".join(
                [
                    str(row["algorithm"]),
                    str(row["gold_notes"]),
                    str(row["predicted_notes"]),
                    f"{100.0 * float(row['note_recall']):.2f}%",
                    f"{100.0 * float(row['note_precision']):.2f}%",
                    f"{100.0 * float(row['matched_exact_midi_accuracy']):.2f}%",
                    f"{100.0 * float(row['end_to_end_exact_midi_accuracy']):.2f}%",
                    "" if row["median_abs_onset_error_ms"] is None else f"{float(row['median_abs_onset_error_ms']):.1f}",
                    "" if row["median_decision_latency_ms"] is None else f"{float(row['median_decision_latency_ms']):.1f}",
                    "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
                ]
            )
        )
    return "\n".join(lines)
