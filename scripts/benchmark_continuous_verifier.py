from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import frame_audio, read_audio, rms_energy, slice_audio, trim_edges
from bass_pitch.benchmark import ManifestItem, load_manifest, write_csv, write_json
from bass_pitch.continuous import _overlap_seconds, frame_times
from bass_pitch.degrade import simulate_phone_amp_capture
from bass_pitch.notes import midi_to_frequency, midi_to_note_name, midi_to_pitch_class, note_name_to_midi, parse_pitch_class
from bass_pitch.verifier import margin_for_allowed_set, score_clip


@dataclass(frozen=True)
class EnergyEvent:
    audio_path: Path
    start_s: float
    end_s: float
    decision_time_s: float
    confidence: float
    frames: int


@dataclass(frozen=True)
class EventMatch:
    item_index: int
    audio_path: Path
    target_start_s: float
    target_end_s: float
    target_midi: int
    target_note: str
    event_index: int | None
    event_start_s: float | None
    event_end_s: float | None
    event_decision_time_s: float | None
    onset_error_s: float | None
    decision_latency_s: float | None
    overlap_s: float
    matched: bool


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.copy()
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(values, kernel, mode="same")


def segment_energy_events(
    y: np.ndarray,
    sr: int,
    *,
    audio_path: Path,
    frame_length: int = 1024,
    hop_length: int = 128,
    onset_threshold: float = 0.08,
    offset_threshold: float = 0.025,
    smooth_s: float = 0.025,
    min_note_duration_s: float = 0.05,
    min_silence_s: float = 0.035,
    merge_gap_s: float = 0.035,
    decision_latency_s: float = 0.08,
    split_onsets: bool = True,
    split_onset_threshold: float = 0.3,
    split_onset_lag_s: float = 0.04,
    split_min_separation_s: float = 0.08,
    split_pre_roll_s: float = 0.025,
    split_flux: bool = True,
    split_flux_threshold: float = 0.55,
    split_flux_fmax: float = 5000.0,
) -> list[EnergyEvent]:
    """Cut a monophonic bass recording into energy-based note events."""

    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    if len(frames) == 0:
        return []
    energies = np.asarray(rms_energy(frames), dtype=np.float64)
    max_energy = float(np.max(energies)) if len(energies) else 0.0
    if max_energy <= 1e-12:
        return []
    energy = energies / max_energy
    smooth_frames = max(1, int(round(smooth_s * sr / hop_length)))
    energy = moving_average(energy, smooth_frames)

    starts, ends = frame_times(len(energy), sr, frame_length, hop_length)
    min_note_frames = max(1, int(math.ceil(min_note_duration_s * sr / hop_length)))
    min_silence_frames = max(1, int(math.ceil(min_silence_s * sr / hop_length)))
    merge_gap_frames = max(0, int(round(merge_gap_s * sr / hop_length)))
    decision_frames = max(1, int(math.ceil(decision_latency_s * sr / hop_length)))
    audio_duration_s = len(y) / sr if sr else 0.0

    regions: list[tuple[int, int, float]] = []
    active = False
    start = 0
    below_count = 0
    index = 0
    while index < len(energy):
        value = float(energy[index])
        if not active:
            if value >= onset_threshold:
                active = True
                start = index
                below_count = 0
        else:
            if value < offset_threshold:
                below_count += 1
                if below_count >= min_silence_frames:
                    stop = index - below_count + 1
                    if stop - start >= min_note_frames:
                        regions.append((start, stop, float(np.max(energy[start:stop]))))
                    active = False
                    below_count = 0
            else:
                below_count = 0
        index += 1
    if active:
        stop = len(energy)
        if stop - start >= min_note_frames:
            regions.append((start, stop, float(np.max(energy[start:stop]))))

    if not regions:
        return []

    merged: list[tuple[int, int, float]] = []
    for region in regions:
        if not merged:
            merged.append(region)
            continue
        prev_start, prev_stop, prev_conf = merged[-1]
        cur_start, cur_stop, cur_conf = region
        if cur_start - prev_stop <= merge_gap_frames:
            merged[-1] = (prev_start, cur_stop, max(prev_conf, cur_conf))
        else:
            merged.append(region)

    raw_peaks: list[int] = []
    if split_onsets:
        log_energy = np.log1p(80.0 * energy)
        lag_frames = max(1, int(round(split_onset_lag_s * sr / hop_length)))
        previous = np.concatenate([np.full(lag_frames, log_energy[0]), log_energy[:-lag_frames]])
        novelty = moving_average(np.maximum(0.0, log_energy - previous), 2)
        min_separation_frames = max(1, int(round(split_min_separation_s * sr / hop_length)))
        last_peak = -10**9
        for peak in range(1, len(novelty) - 1):
            if peak - last_peak < min_separation_frames:
                continue
            if energy[peak] < offset_threshold:
                continue
            if novelty[peak] >= split_onset_threshold and novelty[peak] >= novelty[peak - 1] and novelty[peak] > novelty[peak + 1]:
                raw_peaks.append(peak)
                last_peak = peak

    if split_flux:
        window = np.hanning(frame_length)
        spectra = np.abs(np.fft.rfft(frames.astype(np.float64) * window, axis=1))
        freqs = np.fft.rfftfreq(frame_length, 1.0 / float(sr))
        spectral_mask = (freqs >= 35.0) & (freqs <= min(split_flux_fmax, freqs[-1]))
        if np.any(spectral_mask) and len(spectra) > 1:
            log_spectra = np.log1p(1000.0 * spectra[:, spectral_mask])
            flux = np.zeros(len(log_spectra), dtype=np.float64)
            flux[1:] = np.sum(np.maximum(0.0, np.diff(log_spectra, axis=0)), axis=1)
            flux_scale = float(np.percentile(flux, 99.0))
            if flux_scale > 1e-12:
                flux = moving_average(flux / flux_scale, 2)
                last_peak = -10**9
                min_separation_frames = max(1, int(round(split_min_separation_s * sr / hop_length)))
                for peak in range(1, len(flux) - 1):
                    if peak - last_peak < min_separation_frames:
                        continue
                    if energy[peak] < offset_threshold:
                        continue
                    if flux[peak] >= split_flux_threshold and flux[peak] >= flux[peak - 1] and flux[peak] > flux[peak + 1]:
                        raw_peaks.append(peak)
                        last_peak = peak

    onset_peaks: list[int] = []
    min_separation_frames = max(1, int(round(split_min_separation_s * sr / hop_length)))
    for peak in sorted(set(raw_peaks)):
        if onset_peaks and peak - onset_peaks[-1] < min_separation_frames:
            if energy[peak] > energy[onset_peaks[-1]]:
                onset_peaks[-1] = peak
            continue
        onset_peaks.append(peak)

    split_regions: list[tuple[int, int, float]] = []
    pre_roll_frames = max(0, int(round(split_pre_roll_s * sr / hop_length)))
    for region_start, region_stop, region_confidence in merged:
        points = [region_start]
        for peak in onset_peaks:
            split_point = max(region_start, peak - pre_roll_frames)
            if split_point <= region_start or split_point >= region_stop:
                continue
            if split_point - points[-1] < min_note_frames:
                continue
            points.append(split_point)
        points.append(region_stop)
        for left, right in zip(points, points[1:]):
            if right - left >= min_note_frames:
                split_regions.append((left, right, float(np.max(energy[left:right]))))

    events: list[EnergyEvent] = []
    for start_frame, stop_frame, confidence in split_regions:
        if stop_frame - start_frame < min_note_frames:
            continue
        event_start = max(0.0, float(starts[start_frame]))
        event_end = min(audio_duration_s, float(ends[stop_frame - 1]))
        if event_end <= event_start:
            continue
        decision_frame = min(stop_frame - 1, start_frame + decision_frames - 1)
        events.append(
            EnergyEvent(
                audio_path=audio_path,
                start_s=event_start,
                end_s=event_end,
                decision_time_s=min(audio_duration_s, float(ends[decision_frame])),
                confidence=confidence,
                frames=stop_frame - start_frame,
            )
        )
    return events


def match_events(
    gold: list[tuple[int, ManifestItem]],
    events: list[tuple[int, EnergyEvent]],
    *,
    onset_tolerance_s: float = 0.12,
    min_overlap_s: float = 0.03,
) -> list[EventMatch]:
    unmatched = set(range(len(events)))
    matches: list[EventMatch] = []
    for item_index, item in sorted(gold, key=lambda pair: (pair[1].audio_path, pair[1].start_s or 0.0)):
        if item.start_s is None or item.end_s is None or item.target_midi is None:
            continue
        best_index: int | None = None
        best_score = -float("inf")
        for local_index in list(unmatched):
            _, event = events[local_index]
            if event.audio_path != item.audio_path:
                continue
            onset_error = event.start_s - float(item.start_s)
            overlap = _overlap_seconds(float(item.start_s), float(item.end_s), event.start_s, event.end_s)
            if abs(onset_error) > onset_tolerance_s and overlap < min_overlap_s:
                continue
            score = overlap - 0.05 * abs(onset_error)
            if score > best_score:
                best_score = score
                best_index = local_index
        if best_index is None:
            matches.append(
                EventMatch(
                    item_index=item_index,
                    audio_path=item.audio_path,
                    target_start_s=float(item.start_s),
                    target_end_s=float(item.end_s),
                    target_midi=int(item.target_midi),
                    target_note=midi_to_note_name(int(item.target_midi)),
                    event_index=None,
                    event_start_s=None,
                    event_end_s=None,
                    event_decision_time_s=None,
                    onset_error_s=None,
                    decision_latency_s=None,
                    overlap_s=0.0,
                    matched=False,
                )
            )
            continue
        unmatched.remove(best_index)
        event_index, event = events[best_index]
        matches.append(
            EventMatch(
                item_index=item_index,
                audio_path=item.audio_path,
                target_start_s=float(item.start_s),
                target_end_s=float(item.end_s),
                target_midi=int(item.target_midi),
                target_note=midi_to_note_name(int(item.target_midi)),
                event_index=event_index,
                event_start_s=event.start_s,
                event_end_s=event.end_s,
                event_decision_time_s=event.decision_time_s,
                onset_error_s=event.start_s - float(item.start_s),
                decision_latency_s=event.decision_time_s - float(item.start_s),
                overlap_s=_overlap_seconds(float(item.start_s), float(item.end_s), event.start_s, event.end_s),
                matched=True,
            )
        )
    return matches


def parse_csv_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_midi_set(value: str) -> set[int]:
    midis: set[int] = set()
    for item in parse_csv_list(value):
        try:
            midis.add(int(round(float(item))))
        except ValueError:
            midis.add(note_name_to_midi(item))
    return midis


def parse_pitch_class_set(value: str) -> set[int]:
    return {parse_pitch_class(item) for item in parse_csv_list(value)}


def split_for_item(item: ManifestItem) -> str:
    metadata = item.metadata or {}
    track = metadata.get("track") or item.audio_path.stem
    try:
        track_id = int(str(track))
    except ValueError:
        track_id = sum(ord(ch) for ch in str(track))
    return "test" if track_id % 5 == 0 else "train"


def negative_targets(actual_midi: int, midi_min: int, midi_max: int) -> list[tuple[str, int]]:
    offsets = [
        ("semitone_down", -1),
        ("semitone_up", 1),
        ("whole_step_down", -2),
        ("whole_step_up", 2),
        ("fifth_down", -7),
        ("fifth_up", 7),
        ("octave_down", -12),
        ("octave_up", 12),
    ]
    out: list[tuple[str, int]] = []
    for label, offset in offsets:
        midi = actual_midi + offset
        if midi_min <= midi <= midi_max:
            out.append((label, midi))
    return out


def allowed_midis_for_pitch_classes(candidate_midis: Iterable[int], pitch_classes: set[int]) -> set[int]:
    return {midi for midi in candidate_midis if midi_to_pitch_class(midi) in pitch_classes}


def center_crop(y: np.ndarray, ratio: float) -> np.ndarray:
    if ratio <= 0.0 or ratio >= 1.0 or len(y) == 0:
        return y
    keep = max(1, int(round(len(y) * ratio)))
    start = max(0, (len(y) - keep) // 2)
    return np.ascontiguousarray(y[start : start + keep], dtype=np.float32)


def best_threshold(rows: list[dict[str, object]]) -> float:
    finite_rows = [row for row in rows if np.isfinite(float(row["margin"]))]
    if not finite_rows:
        return float("inf")
    margins = sorted(set(float(row["margin"]) for row in finite_rows))
    thresholds = [margins[0] - 1e-6]
    thresholds.extend((left + right) * 0.5 for left, right in zip(margins, margins[1:]))
    thresholds.append(margins[-1] + 1e-6)
    best = thresholds[0]
    best_key = (-1.0, -1.0, 0.0)
    for threshold in thresholds:
        metrics = confusion(rows, threshold)
        key = (
            float(metrics["balanced_accuracy"]),
            float(metrics["negative_recall"]),
            -abs(float(metrics["positive_recall"]) - float(metrics["negative_recall"])),
        )
        if key > best_key:
            best_key = key
            best = threshold
    return float(best)


def confusion(rows: list[dict[str, object]], threshold: float) -> dict[str, object]:
    tp = fp = fn = tn = unknown = 0
    for row in rows:
        margin = float(row["margin"])
        positive = bool(row["positive"])
        if not np.isfinite(margin):
            unknown += 1
            accepted = False
        else:
            accepted = margin >= threshold
        if positive and accepted:
            tp += 1
        elif positive and not accepted:
            fn += 1
        elif not positive and accepted:
            fp += 1
        else:
            tn += 1
    items = tp + fp + fn + tn
    positive_items = tp + fn
    negative_items = fp + tn
    positive_recall = tp / positive_items if positive_items else 0.0
    negative_recall = tn / negative_items if negative_items else 0.0
    return {
        "items": items,
        "positive_items": positive_items,
        "negative_items": negative_items,
        "accuracy": (tp + tn) / items if items else 0.0,
        "balanced_accuracy": 0.5 * (positive_recall + negative_recall) if items else 0.0,
        "positive_recall": positive_recall,
        "negative_recall": negative_recall,
        "false_accept_rate": fp / negative_items if negative_items else 0.0,
        "false_reject_rate": fn / positive_items if positive_items else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "unknown": unknown,
    }


def format_summary(summary: list[dict[str, object]]) -> str:
    headers = ["task", "method", "split", "note_rec", "note_prec", "items", "pos", "bal_acc", "acc", "recall", "FAR", "rt"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in summary:
        if row["split"] != "test":
            continue
        lines.append(
            " | ".join(
                [
                    str(row["task"]),
                    str(row["method"]),
                    str(row["split"]),
                    f"{100.0 * float(row['note_recall']):.2f}%",
                    f"{100.0 * float(row['note_precision']):.2f}%",
                    str(row["items"]),
                    str(row["positive_items"]),
                    f"{100.0 * float(row['balanced_accuracy']):.2f}%",
                    f"{100.0 * float(row['accuracy']):.2f}%",
                    f"{100.0 * float(row['positive_recall']):.2f}%",
                    f"{100.0 * float(row['false_accept_rate']):.2f}%",
                    "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
                ]
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark continuous energy segmentation plus target-conditioned verifier.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--midi-min", type=int, default=28)
    parser.add_argument("--midi-max", type=int, default=67)
    parser.add_argument("--tasks", default="exact,cm7-pc,cm7-abs")
    parser.add_argument("--cm7-pitch-classes", default="C,Eb,G,Bb")
    parser.add_argument("--cm7-absolute-midis", default="C2,Eb2,G2,Bb2")
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--degradation", choices=["none", "phone_amp"], default="none")
    parser.add_argument("--event-frame-length", type=int, default=1024)
    parser.add_argument("--event-hop-length", type=int, default=128)
    parser.add_argument("--onset-threshold", type=float, default=0.08)
    parser.add_argument("--offset-threshold", type=float, default=0.025)
    parser.add_argument("--energy-smooth-s", type=float, default=0.025)
    parser.add_argument("--min-note-duration-s", type=float, default=0.05)
    parser.add_argument("--min-silence-s", type=float, default=0.035)
    parser.add_argument("--merge-gap-s", type=float, default=0.035)
    parser.add_argument("--no-split-onsets", action="store_true")
    parser.add_argument("--split-onset-threshold", type=float, default=0.3)
    parser.add_argument("--split-onset-lag-s", type=float, default=0.04)
    parser.add_argument("--split-min-separation-s", type=float, default=0.08)
    parser.add_argument("--split-pre-roll-s", type=float, default=0.025)
    parser.add_argument("--no-split-flux", action="store_true")
    parser.add_argument("--split-flux-threshold", type=float, default=0.55)
    parser.add_argument("--split-flux-fmax", type=float, default=5000.0)
    parser.add_argument("--onset-tolerance-s", type=float, default=0.12)
    parser.add_argument("--min-overlap-s", type=float, default=0.03)
    parser.add_argument("--stable-center-ratio", type=float, default=1.0)
    parser.add_argument("--trim-event-edges-ms", type=float, default=0.0)
    parser.add_argument("--verifier-frame-length", type=int, default=4096)
    parser.add_argument("--verifier-hop-length", type=int, default=1024)
    parser.add_argument("--verifier-energy-threshold", type=float, default=0.08)
    parser.add_argument("--fmin", type=float, default=35.0)
    parser.add_argument("--fmax", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = set(parse_csv_list(args.tasks))
    candidate_midis = tuple(range(args.midi_min, args.midi_max + 1))
    fmax = float(args.fmax) if args.fmax is not None else midi_to_frequency(args.midi_max) * 1.05
    items = [item for item in load_manifest(args.manifest, dataset_root=args.dataset_root) if item.target_midi is not None]
    if args.limit is not None:
        items = items[: args.limit]
    if not items:
        raise ValueError("No manifest items with target MIDI.")

    audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    by_audio: dict[Path, list[tuple[int, ManifestItem]]] = {}
    for index, item in enumerate(items):
        by_audio.setdefault(item.audio_path, []).append((index, item))

    all_events: list[EnergyEvent] = []
    events_by_audio: dict[Path, list[tuple[int, EnergyEvent]]] = {}
    elapsed_by_audio: dict[Path, float] = {}
    duration_by_audio: dict[Path, float] = {}
    score_by_event: dict[int, dict[str, np.ndarray]] = {}

    for audio_path in sorted(by_audio):
        sr, y = read_audio(audio_path, target_sr=args.target_sr)
        if args.degradation == "phone_amp":
            y = simulate_phone_amp_capture(y, sr)
        elif args.degradation != "none":
            raise ValueError(f"Unsupported degradation {args.degradation!r}.")
        audio_cache[audio_path] = (sr, y)
        duration_by_audio[audio_path] = len(y) / sr if sr else 0.0

        start_time = time.perf_counter()
        events = segment_energy_events(
            y,
            sr,
            audio_path=audio_path,
            frame_length=args.event_frame_length,
            hop_length=args.event_hop_length,
            onset_threshold=args.onset_threshold,
            offset_threshold=args.offset_threshold,
            smooth_s=args.energy_smooth_s,
            min_note_duration_s=args.min_note_duration_s,
            min_silence_s=args.min_silence_s,
            merge_gap_s=args.merge_gap_s,
            split_onsets=not args.no_split_onsets,
            split_onset_threshold=args.split_onset_threshold,
            split_onset_lag_s=args.split_onset_lag_s,
            split_min_separation_s=args.split_min_separation_s,
            split_pre_roll_s=args.split_pre_roll_s,
            split_flux=not args.no_split_flux,
            split_flux_threshold=args.split_flux_threshold,
            split_flux_fmax=args.split_flux_fmax,
        )
        event_pairs: list[tuple[int, EnergyEvent]] = []
        for event in events:
            event_index = len(all_events)
            all_events.append(event)
            event_pairs.append((event_index, event))
            clip = slice_audio(y, sr, event.start_s, event.end_s)
            clip = trim_edges(clip, sr, args.trim_event_edges_ms)
            clip = center_crop(clip, args.stable_center_ratio)
            scores = score_clip(
                clip,
                sr,
                candidate_midis=candidate_midis,
                frame_length=args.verifier_frame_length,
                hop_length=args.verifier_hop_length,
                energy_threshold=args.verifier_energy_threshold,
                fmin=args.fmin,
                fmax=fmax,
            )
            score_by_event[event_index] = scores.method_scores
        elapsed_by_audio[audio_path] = time.perf_counter() - start_time
        events_by_audio[audio_path] = event_pairs

    gold_pairs = [(index, item) for index, item in enumerate(items)]
    event_pairs_all = [(index, event) for index, event in enumerate(all_events)]
    matches = match_events(
        gold_pairs,
        event_pairs_all,
        onset_tolerance_s=args.onset_tolerance_s,
        min_overlap_s=args.min_overlap_s,
    )
    match_by_item = {match.item_index: match for match in matches}

    cm7_pc_midis = allowed_midis_for_pitch_classes(candidate_midis, parse_pitch_class_set(args.cm7_pitch_classes))
    cm7_abs_midis = parse_midi_set(args.cm7_absolute_midis)
    midi_min = min(candidate_midis)
    midi_max = max(candidate_midis)
    trial_rows: list[dict[str, object]] = []

    for item_index, item in enumerate(items):
        match = match_by_item.get(item_index)
        split = split_for_item(item)
        expression_style = (item.metadata or {}).get("expression_style", "")
        event_scores = score_by_event.get(match.event_index) if match and match.event_index is not None else None
        for method in ("hps_margin", "harmonic_template", "combined_margin"):
            scores = event_scores.get(method) if event_scores is not None else None
            if scores is None:
                scores = np.full(len(candidate_midis), -np.inf, dtype=np.float64)
            if "exact" in tasks:
                trials = [("positive", "actual", int(item.target_midi))]
                trials.extend(("negative", label, midi) for label, midi in negative_targets(int(item.target_midi), midi_min, midi_max))
                for label, negative_type, target_midi in trials:
                    margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                        np.asarray(scores, dtype=np.float64),
                        candidate_midis,
                        {target_midi},
                    )
                    trial_rows.append(
                        {
                            "task": "exact-current-target",
                            "method": method,
                            "split": split,
                            "expression_style": expression_style,
                            "item_index": item_index,
                            "event_index": "" if match is None else match.event_index,
                            "matched": bool(match.matched) if match else False,
                            "audio_path": str(item.audio_path),
                            "target_midi": int(item.target_midi),
                            "target_note": midi_to_note_name(int(item.target_midi)),
                            "trial_midi": target_midi,
                            "trial_note": midi_to_note_name(target_midi),
                            "negative_type": negative_type,
                            "positive": label == "positive",
                            "margin": margin,
                            "best_allowed_midi": best_allowed,
                            "best_disallowed_midi": best_disallowed,
                            "allowed_score": allowed_score,
                            "disallowed_score": disallowed_score,
                        }
                    )
            if "cm7-pc" in tasks:
                positive = int(item.target_midi) in cm7_pc_midis
                margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                    np.asarray(scores, dtype=np.float64),
                    candidate_midis,
                    cm7_pc_midis,
                )
                trial_rows.append(
                    {
                        "task": "cm7-pitch-class",
                        "method": method,
                        "split": split,
                        "expression_style": expression_style,
                        "item_index": item_index,
                        "event_index": "" if match is None else match.event_index,
                        "matched": bool(match.matched) if match else False,
                        "audio_path": str(item.audio_path),
                        "target_midi": int(item.target_midi),
                        "target_note": midi_to_note_name(int(item.target_midi)),
                        "trial_midi": "",
                        "trial_note": "",
                        "negative_type": "dataset",
                        "positive": positive,
                        "margin": margin,
                        "best_allowed_midi": best_allowed,
                        "best_disallowed_midi": best_disallowed,
                        "allowed_score": allowed_score,
                        "disallowed_score": disallowed_score,
                    }
                )
            if "cm7-abs" in tasks:
                positive = int(item.target_midi) in cm7_abs_midis
                margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                    np.asarray(scores, dtype=np.float64),
                    candidate_midis,
                    cm7_abs_midis,
                )
                trial_rows.append(
                    {
                        "task": "cm7-absolute",
                        "method": method,
                        "split": split,
                        "expression_style": expression_style,
                        "item_index": item_index,
                        "event_index": "" if match is None else match.event_index,
                        "matched": bool(match.matched) if match else False,
                        "audio_path": str(item.audio_path),
                        "target_midi": int(item.target_midi),
                        "target_note": midi_to_note_name(int(item.target_midi)),
                        "trial_midi": "",
                        "trial_note": "",
                        "negative_type": "dataset",
                        "positive": positive,
                        "margin": margin,
                        "best_allowed_midi": best_allowed,
                        "best_disallowed_midi": best_disallowed,
                        "allowed_score": allowed_score,
                        "disallowed_score": disallowed_score,
                    }
                )

    thresholds: dict[tuple[str, str], float] = {}
    for task in sorted({str(row["task"]) for row in trial_rows}):
        for method in sorted({str(row["method"]) for row in trial_rows if row["task"] == task}):
            train_rows = [row for row in trial_rows if row["task"] == task and row["method"] == method and row["split"] == "train"]
            thresholds[(task, method)] = best_threshold(train_rows)

    gold_count = len(items)
    matched_count = sum(1 for match in matches if match.matched)
    predicted_count = len(all_events)
    false_positive_count = max(0, predicted_count - matched_count)
    onset_errors = [match.onset_error_s for match in matches if match.onset_error_s is not None]
    latencies = [match.decision_latency_s for match in matches if match.decision_latency_s is not None]
    total_elapsed = sum(elapsed_by_audio.values())
    total_duration = sum(duration_by_audio.values())
    note_recall = matched_count / gold_count if gold_count else 0.0
    note_precision = matched_count / predicted_count if predicted_count else 0.0
    real_time_factor = total_duration / total_elapsed if total_elapsed > 0.0 else None

    summary_rows: list[dict[str, object]] = []
    for task in sorted({str(row["task"]) for row in trial_rows}):
        for method in sorted({str(row["method"]) for row in trial_rows if row["task"] == task}):
            threshold = thresholds[(task, method)]
            for split in ("train", "test", "all"):
                rows = [
                    row
                    for row in trial_rows
                    if row["task"] == task and row["method"] == method and (split == "all" or row["split"] == split)
                ]
                metrics = confusion(rows, threshold)
                summary_rows.append(
                    {
                        "task": task,
                        "method": method,
                        "split": split,
                        "threshold_from_train": threshold,
                        "gold_notes": gold_count,
                        "predicted_events": predicted_count,
                        "matched_events": matched_count,
                        "false_positive_events": false_positive_count,
                        "note_recall": note_recall,
                        "note_precision": note_precision,
                        "median_abs_onset_error_ms": 1000.0 * float(np.median(np.abs(onset_errors))) if onset_errors else None,
                        "median_decision_latency_ms": 1000.0 * float(np.median(latencies)) if latencies else None,
                        "real_time_factor": real_time_factor,
                        **metrics,
                    }
                )

    event_rows = [
        {
            "event_index": index,
            "audio_path": str(event.audio_path),
            "start_s": event.start_s,
            "end_s": event.end_s,
            "decision_time_s": event.decision_time_s,
            "duration_s": event.end_s - event.start_s,
            "confidence": event.confidence,
            "frames": event.frames,
        }
        for index, event in enumerate(all_events)
    ]
    match_rows = [
        {
            "item_index": match.item_index,
            "audio_path": str(match.audio_path),
            "target_start_s": match.target_start_s,
            "target_end_s": match.target_end_s,
            "target_midi": match.target_midi,
            "target_note": match.target_note,
            "event_index": "" if match.event_index is None else match.event_index,
            "event_start_s": match.event_start_s,
            "event_end_s": match.event_end_s,
            "event_decision_time_s": match.event_decision_time_s,
            "onset_error_s": match.onset_error_s,
            "decision_latency_s": match.decision_latency_s,
            "overlap_s": match.overlap_s,
            "matched": match.matched,
        }
        for match in matches
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "continuous_verifier_events.csv", event_rows)
    write_csv(args.out_dir / "continuous_verifier_matches.csv", match_rows)
    write_csv(args.out_dir / "continuous_verifier_trials.csv", trial_rows)
    write_csv(args.out_dir / "continuous_verifier_summary.csv", summary_rows)
    write_json(args.out_dir / "continuous_verifier_summary.json", summary_rows)
    print(format_summary(summary_rows))
    print(f"\nWrote continuous verifier benchmark to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
