from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bass_pitch.audio import frame_audio, read_audio, rms_energy, slice_audio, trim_edges
from bass_pitch.benchmark import ManifestItem, load_manifest, write_csv, write_json
from bass_pitch.degrade import simulate_phone_amp_capture
from bass_pitch.notes import midi_to_frequency, midi_to_note_name
from bass_pitch.preprocess import apply_preprocess_chain
from bass_pitch.verifier import VERIFIER_METHODS, margin_for_allowed_set, score_clip
from benchmark_onsets import compute_novelty, moving_average, peak_candidates, split_for_item


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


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


def center_crop(y: np.ndarray, ratio: float) -> np.ndarray:
    if ratio <= 0.0 or ratio >= 1.0 or len(y) == 0:
        return y
    keep = max(1, int(round(len(y) * ratio)))
    start = max(0, (len(y) - keep) // 2)
    return np.ascontiguousarray(y[start : start + keep], dtype=np.float32)


def energy_envelope(
    y: np.ndarray,
    sr: int,
    *,
    frame_length: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    frames = frame_audio(y, frame_length=frame_length, hop_length=hop_length)
    if len(frames) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    energy = np.asarray(rms_energy(frames), dtype=np.float64)
    energy = moving_average(energy, max(1, int(round(0.006 * sr / hop_length))))
    times = np.arange(len(energy), dtype=np.float64) * float(hop_length) / float(sr)
    return times, energy


def _safe_time(
    time_s: float,
    audio_duration_s: float,
) -> float:
    return float(max(0.0, min(audio_duration_s, time_s)))


def refine_energy_crossing(
    envelope_times: np.ndarray,
    envelope: np.ndarray,
    peak_time_s: float,
    audio_duration_s: float,
    *,
    lookback_s: float,
    forward_s: float,
    crossing_ratio: float,
) -> tuple[float, str]:
    if len(envelope_times) == 0 or len(envelope) == 0:
        return _safe_time(peak_time_s, audio_duration_s), "empty_envelope"

    low = max(0.0, peak_time_s - lookback_s)
    high = min(audio_duration_s, peak_time_s + forward_s)
    mask = (envelope_times >= low) & (envelope_times <= high)
    indices = np.flatnonzero(mask)
    if len(indices) < 2:
        return _safe_time(peak_time_s, audio_duration_s), "no_window"

    peak_index = int(np.searchsorted(envelope_times, peak_time_s, side="left"))
    peak_index = max(indices[0], min(indices[-1], peak_index))
    search_indices = indices[indices <= peak_index]
    if len(search_indices) < 2:
        return _safe_time(peak_time_s, audio_duration_s), "no_pre_peak"

    local_peak = float(np.max(envelope[indices]))
    baseline = float(np.percentile(envelope[search_indices], 10.0))
    if local_peak <= baseline + 1e-10:
        return _safe_time(peak_time_s, audio_duration_s), "flat_envelope"

    threshold = baseline + float(np.clip(crossing_ratio, 0.0, 1.0)) * (local_peak - baseline)
    above = envelope[search_indices] >= threshold
    if not np.any(above):
        return _safe_time(peak_time_s, audio_duration_s), "no_crossing"

    first_above_pos = int(np.argmax(above))
    crossing_index = int(search_indices[first_above_pos])
    if first_above_pos == 0:
        return _safe_time(float(envelope_times[crossing_index]), audio_duration_s), "first_above"

    prev_index = int(search_indices[first_above_pos - 1])
    prev_value = float(envelope[prev_index])
    curr_value = float(envelope[crossing_index])
    if curr_value <= prev_value + 1e-12:
        return _safe_time(float(envelope_times[crossing_index]), audio_duration_s), "crossing"

    alpha = (threshold - prev_value) / (curr_value - prev_value)
    refined = float(envelope_times[prev_index] + alpha * (envelope_times[crossing_index] - envelope_times[prev_index]))
    return _safe_time(refined, audio_duration_s), "crossing_interp"


def refine_max_slope(
    envelope_times: np.ndarray,
    envelope: np.ndarray,
    peak_time_s: float,
    audio_duration_s: float,
    *,
    lookback_s: float,
    forward_s: float,
) -> tuple[float, str]:
    if len(envelope_times) == 0 or len(envelope) == 0:
        return _safe_time(peak_time_s, audio_duration_s), "empty_envelope"

    low = max(0.0, peak_time_s - lookback_s)
    high = min(audio_duration_s, peak_time_s + forward_s)
    mask = (envelope_times >= low) & (envelope_times <= high)
    indices = np.flatnonzero(mask)
    if len(indices) < 3:
        return _safe_time(peak_time_s, audio_duration_s), "no_window"

    local = envelope[indices]
    slopes = np.diff(local)
    if len(slopes) == 0 or float(np.max(slopes)) <= 1e-12:
        return _safe_time(peak_time_s, audio_duration_s), "flat_envelope"
    slope_pos = int(np.argmax(slopes)) + 1
    refined = float(envelope_times[int(indices[slope_pos])])
    return _safe_time(refined, audio_duration_s), "max_slope"


def refine_selected_time(
    method: str,
    raw_time_s: float | None,
    *,
    audio_path: Path,
    envelope_cache: dict[Path, tuple[np.ndarray, np.ndarray]],
    duration_by_audio: dict[Path, float],
    learned_offset_s: float,
    lookback_s: float,
    forward_s: float,
    crossing_ratio: float,
) -> tuple[float | None, float, str]:
    if raw_time_s is None:
        return None, 0.0, "no_candidate"

    audio_duration_s = duration_by_audio[audio_path]
    if method == "none":
        refined = _safe_time(raw_time_s, audio_duration_s)
        return refined, refined - raw_time_s, "none"
    if method == "learned_offset":
        refined = _safe_time(raw_time_s - learned_offset_s, audio_duration_s)
        return refined, refined - raw_time_s, "learned_offset"

    envelope_times, envelope = envelope_cache[audio_path]
    if method == "energy_crossing":
        refined, status = refine_energy_crossing(
            envelope_times,
            envelope,
            raw_time_s,
            audio_duration_s,
            lookback_s=lookback_s,
            forward_s=forward_s,
            crossing_ratio=crossing_ratio,
        )
        return refined, refined - raw_time_s, status
    if method == "max_slope":
        refined, status = refine_max_slope(
            envelope_times,
            envelope,
            raw_time_s,
            audio_duration_s,
            lookback_s=lookback_s,
            forward_s=forward_s,
        )
        return refined, refined - raw_time_s, status
    raise KeyError(f"Unknown onset refine method {method!r}.")


def select_candidate(
    candidates: list[tuple[float, float]],
    expected_time_s: float,
    window_s: float,
    time_prior_weight: float,
) -> tuple[float | None, float | None]:
    low = expected_time_s - window_s
    high = expected_time_s + window_s
    inside = [(time_s, score) for time_s, score in candidates if low <= time_s <= high]
    if not inside:
        return None, None

    def selection_score(row: tuple[float, float]) -> float:
        time_s, score = row
        if window_s <= 1e-9:
            return score
        return score - time_prior_weight * abs(time_s - expected_time_s) / window_s

    time_s, score = max(inside, key=lambda row: (selection_score(row), row[1]))
    return float(time_s), float(score)


def independent_candidate_assignments(
    audio_items: list[tuple[int, ManifestItem]],
    candidates: list[tuple[float, float]],
    *,
    window_s: float,
    time_prior_weight: float,
) -> dict[int, tuple[float | None, float | None]]:
    return {
        item_index: select_candidate(candidates, float(item.start_s), window_s, time_prior_weight)
        for item_index, item in audio_items
    }


def monotonic_dp_candidate_assignments(
    audio_items: list[tuple[int, ManifestItem]],
    candidates: list[tuple[float, float]],
    *,
    window_s: float,
    time_prior_weight: float,
    novelty_weight: float,
    miss_penalty: float,
) -> dict[int, tuple[float | None, float | None]]:
    ordered_items = sorted(audio_items, key=lambda row: float(row[1].start_s))
    ordered_candidates = sorted(candidates, key=lambda row: row[0])
    n_items = len(ordered_items)
    n_candidates = len(ordered_candidates)
    if n_items == 0:
        return {}
    if n_candidates == 0:
        return {item_index: (None, None) for item_index, _ in ordered_items}

    dp = np.full((n_items + 1, n_candidates + 1), -np.inf, dtype=np.float64)
    back = np.zeros((n_items + 1, n_candidates + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for item_pos in range(n_items + 1):
        for candidate_pos in range(n_candidates + 1):
            value = float(dp[item_pos, candidate_pos])
            if not np.isfinite(value):
                continue

            if candidate_pos < n_candidates:
                if value > dp[item_pos, candidate_pos + 1]:
                    dp[item_pos, candidate_pos + 1] = value
                    back[item_pos, candidate_pos + 1] = 2

            if item_pos < n_items:
                skip_score = value - miss_penalty
                if skip_score > dp[item_pos + 1, candidate_pos]:
                    dp[item_pos + 1, candidate_pos] = skip_score
                    back[item_pos + 1, candidate_pos] = 1

            if item_pos < n_items and candidate_pos < n_candidates:
                _, item = ordered_items[item_pos]
                candidate_time, candidate_score = ordered_candidates[candidate_pos]
                expected_time = float(item.start_s)
                if abs(candidate_time - expected_time) <= window_s:
                    normalized_error = abs(candidate_time - expected_time) / max(window_s, 1e-9)
                    assign_score = value + novelty_weight * float(candidate_score) - time_prior_weight * normalized_error
                    if assign_score > dp[item_pos + 1, candidate_pos + 1]:
                        dp[item_pos + 1, candidate_pos + 1] = assign_score
                        back[item_pos + 1, candidate_pos + 1] = 3

    assignments: dict[int, tuple[float | None, float | None]] = {
        item_index: (None, None) for item_index, _ in ordered_items
    }
    item_pos = n_items
    candidate_pos = n_candidates
    while item_pos > 0 or candidate_pos > 0:
        move = int(back[item_pos, candidate_pos])
        if move == 3:
            item_index, _ = ordered_items[item_pos - 1]
            candidate_time, candidate_score = ordered_candidates[candidate_pos - 1]
            assignments[item_index] = (float(candidate_time), float(candidate_score))
            item_pos -= 1
            candidate_pos -= 1
        elif move == 2:
            candidate_pos -= 1
        elif move == 1:
            item_pos -= 1
        else:
            if candidate_pos > 0:
                candidate_pos -= 1
            else:
                item_pos -= 1
    return assignments


def candidate_assignments_by_item(
    by_audio: dict[Path, list[tuple[int, ManifestItem]]],
    candidates_by_audio: dict[Path, list[tuple[float, float]]],
    *,
    assignment_method: str,
    window_s: float,
    time_prior_weight: float,
    novelty_weight: float,
    miss_penalty: float,
) -> dict[int, tuple[float | None, float | None]]:
    assignments: dict[int, tuple[float | None, float | None]] = {}
    for audio_path, audio_items in by_audio.items():
        candidates = candidates_by_audio.get(audio_path, [])
        if assignment_method == "independent":
            local = independent_candidate_assignments(
                audio_items,
                candidates,
                window_s=window_s,
                time_prior_weight=time_prior_weight,
            )
        elif assignment_method == "monotonic_dp":
            local = monotonic_dp_candidate_assignments(
                audio_items,
                candidates,
                window_s=window_s,
                time_prior_weight=time_prior_weight,
                novelty_weight=novelty_weight,
                miss_penalty=miss_penalty,
            )
        else:
            raise KeyError(f"Unknown candidate assignment method {assignment_method!r}.")
        assignments.update(local)
    return assignments


def learned_selected_offset(
    indexed_items: list[tuple[int, ManifestItem]],
    candidates_by_audio: dict[Path, list[tuple[float, float]]],
    *,
    window_s: float,
    time_prior_weight: float,
    max_abs_s: float,
) -> float:
    errors: list[float] = []
    for _, item in indexed_items:
        if split_for_item(item) != "train":
            continue
        selected_time, _ = select_candidate(
            candidates_by_audio.get(item.audio_path, []),
            float(item.start_s),
            window_s,
            time_prior_weight,
        )
        if selected_time is not None:
            errors.append(float(selected_time) - float(item.start_s))
    if not errors:
        return 0.0
    offset = float(np.median(errors))
    return float(np.clip(offset, -abs(max_abs_s), abs(max_abs_s)))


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
        "trial_items": items,
        "positive_items": positive_items,
        "negative_items": negative_items,
        "trial_accuracy": (tp + tn) / items if items else 0.0,
        "trial_balanced_accuracy": 0.5 * (positive_recall + negative_recall) if items else 0.0,
        "pitch_recall": positive_recall,
        "negative_recall": negative_recall,
        "pitch_false_accept_rate": fp / negative_items if negative_items else 0.0,
        "pitch_false_reject_rate": fn / positive_items if positive_items else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "unknown": unknown,
    }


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
            float(metrics["trial_balanced_accuracy"]),
            float(metrics["negative_recall"]),
            -abs(float(metrics["pitch_recall"]) - float(metrics["negative_recall"])),
        )
        if key > best_key:
            best_key = key
            best = threshold
    return float(best)


def timing_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    selected = [row for row in rows if row["selected_time_s"] != ""]
    errors = [float(row["timing_error_s"]) for row in selected]
    total = len(rows)
    selected_keys = [
        (str(row["audio_path"]), round(float(row["selected_time_s"]), 6))
        for row in selected
    ]
    unique_selected = len(set(selected_keys))
    duplicate_selected = len(selected_keys) - unique_selected

    def hit_rate(tolerance_s: float) -> float:
        return sum(1 for error in errors if abs(error) <= tolerance_s) / total if total else 0.0

    return {
        "score_items": total,
        "selected_items": len(selected),
        "unique_selected_items": unique_selected,
        "duplicate_selected_assignments": duplicate_selected,
        "candidate_coverage": len(selected) / total if total else 0.0,
        "timing_hit_25ms": hit_rate(0.025),
        "timing_hit_50ms": hit_rate(0.050),
        "timing_hit_80ms": hit_rate(0.080),
        "timing_hit_120ms": hit_rate(0.120),
        "median_timing_error_ms": 1000.0 * float(np.median(errors)) if errors else None,
        "median_abs_timing_error_ms": 1000.0 * float(np.median(np.abs(errors))) if errors else None,
        "p90_abs_timing_error_ms": 1000.0 * float(np.percentile(np.abs(errors), 90)) if errors else None,
    }


def combined_rates(item_rows: list[dict[str, object]], positive_trials: list[dict[str, object]], threshold: float) -> dict[str, object]:
    accepted_by_item: dict[int, bool] = {}
    for trial in positive_trials:
        margin = float(trial["margin"])
        accepted_by_item[int(trial["item_index"])] = np.isfinite(margin) and margin >= threshold

    total = len(item_rows)

    def combined(tolerance_s: float) -> float:
        hits = 0
        for row in item_rows:
            if row["selected_time_s"] == "":
                continue
            if not accepted_by_item.get(int(row["item_index"]), False):
                continue
            if abs(float(row["timing_error_s"])) <= tolerance_s:
                hits += 1
        return hits / total if total else 0.0

    return {
        "combined_hit_25ms": combined(0.025),
        "combined_hit_50ms": combined(0.050),
        "combined_hit_80ms": combined(0.080),
        "combined_hit_120ms": combined(0.120),
    }


def format_summary(summary: list[dict[str, object]]) -> str:
    headers = [
        "onset",
        "pick",
        "assign",
        "refine",
        "verifier",
        "win",
        "split",
        "coverage",
        "t50",
        "pitch_rec",
        "FAR",
        "combined50",
        "combined80",
        "abs_ms",
        "rt",
    ]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in summary:
        if row["split"] != "test":
            continue
        lines.append(
            " | ".join(
                [
                    str(row["onset_algorithm"]),
                    str(row.get("peak_pick_mode", "")),
                    str(row.get("candidate_assignment", "")),
                    str(row["onset_refine_method"]),
                    str(row["verifier_method"]),
                    f"{1000.0 * float(row['window_s']):.0f}ms",
                    str(row["split"]),
                    f"{100.0 * float(row['candidate_coverage']):.2f}%",
                    f"{100.0 * float(row['timing_hit_50ms']):.2f}%",
                    f"{100.0 * float(row['pitch_recall']):.2f}%",
                    f"{100.0 * float(row['pitch_false_accept_rate']):.2f}%",
                    f"{100.0 * float(row['combined_hit_50ms']):.2f}%",
                    f"{100.0 * float(row['combined_hit_80ms']):.2f}%",
                    "" if row["median_abs_timing_error_ms"] is None else f"{float(row['median_abs_timing_error_ms']):.1f}",
                    "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
                ]
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark score-aware onset windows plus target verifier.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--algorithms", default="energy_rise,hfc,superflux,energy_flux_max")
    parser.add_argument("--verifier-methods", default="hps_margin,combined_margin")
    parser.add_argument("--windows-s", default="0.08,0.15,0.25,0.5")
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--degradation", choices=["none", "phone_amp"], default="none")
    parser.add_argument("--onset-preprocess", default="none")
    parser.add_argument("--verifier-preprocess", default="none")
    parser.add_argument("--onset-frame-length", type=int, default=1024)
    parser.add_argument("--onset-hop-length", type=int, default=128)
    parser.add_argument("--onset-fmin", type=float, default=35.0)
    parser.add_argument("--onset-fmax", type=float, default=5000.0)
    parser.add_argument("--min-separation-s", type=float, default=0.05)
    parser.add_argument("--include-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--peak-pick-mode", choices=["chronological", "score_nms"], default="score_nms")
    parser.add_argument("--candidate-assignment", choices=["independent", "monotonic_dp"], default="independent")
    parser.add_argument("--assignment-novelty-weight", type=float, default=1.0)
    parser.add_argument("--assignment-miss-penalty", type=float, default=0.25)
    parser.add_argument(
        "--onset-refine-methods",
        default="none",
        help="Comma-separated time-refinement methods: none,learned_offset,energy_crossing,max_slope.",
    )
    parser.add_argument("--onset-refine-lookback-s", type=float, default=0.12)
    parser.add_argument("--onset-refine-forward-s", type=float, default=0.03)
    parser.add_argument("--onset-refine-energy-frame-length", type=int, default=256)
    parser.add_argument("--onset-refine-energy-hop-length", type=int, default=32)
    parser.add_argument("--onset-refine-crossing-ratio", type=float, default=0.2)
    parser.add_argument("--learned-offset-max-abs-s", type=float, default=0.08)
    parser.add_argument(
        "--time-prior-weight",
        type=float,
        default=0.0,
        help="Penalty applied to candidates far from the expected score time, relative to window size.",
    )
    parser.add_argument("--midi-min", type=int, default=28)
    parser.add_argument("--midi-max", type=int, default=67)
    parser.add_argument("--pitch-delay-s", type=float, default=0.0)
    parser.add_argument("--pitch-duration-s", type=float, default=0.18)
    parser.add_argument("--pitch-center-ratio", type=float, default=1.0)
    parser.add_argument("--pitch-trim-ms", type=float, default=0.0)
    parser.add_argument("--verifier-frame-length", type=int, default=4096)
    parser.add_argument("--verifier-hop-length", type=int, default=1024)
    parser.add_argument("--verifier-energy-threshold", type=float, default=0.08)
    parser.add_argument("--pitch-fmin", type=float, default=35.0)
    parser.add_argument("--pitch-fmax", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = parse_csv_strings(args.algorithms)
    verifier_methods = parse_csv_strings(args.verifier_methods)
    unknown_verifier_methods = sorted(set(verifier_methods) - set(VERIFIER_METHODS))
    if unknown_verifier_methods:
        raise KeyError(f"Unknown verifier methods: {', '.join(unknown_verifier_methods)}")
    refine_methods = parse_csv_strings(args.onset_refine_methods)
    windows = parse_csv_floats(args.windows_s)
    candidate_midis = tuple(range(args.midi_min, args.midi_max + 1))
    pitch_fmax = float(args.pitch_fmax) if args.pitch_fmax is not None else midi_to_frequency(args.midi_max) * 1.05
    supported_refine_methods = {"none", "learned_offset", "energy_crossing", "max_slope"}
    unknown_refine_methods = sorted(set(refine_methods) - supported_refine_methods)
    if unknown_refine_methods:
        raise KeyError(f"Unknown onset refine methods: {', '.join(unknown_refine_methods)}")

    items = [item for item in load_manifest(args.manifest, dataset_root=args.dataset_root) if item.start_s is not None and item.target_midi is not None]
    if args.limit is not None:
        items = items[: args.limit]
    indexed_items = list(enumerate(items))

    by_audio: dict[Path, list[tuple[int, ManifestItem]]] = {}
    for index, item in indexed_items:
        by_audio.setdefault(item.audio_path, []).append((index, item))

    onset_audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    verifier_audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    duration_by_audio: dict[Path, float] = {}
    for audio_path in sorted(by_audio):
        sr, y = read_audio(audio_path, target_sr=args.target_sr)
        if args.degradation == "phone_amp":
            y = simulate_phone_amp_capture(y, sr)
        elif args.degradation != "none":
            raise ValueError(f"Unsupported degradation {args.degradation!r}.")
        onset_audio_cache[audio_path] = (sr, apply_preprocess_chain(y, sr, args.onset_preprocess))
        verifier_audio_cache[audio_path] = (sr, apply_preprocess_chain(y, sr, args.verifier_preprocess))
        duration_by_audio[audio_path] = len(y) / sr if sr else 0.0

    envelope_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    if any(method in {"energy_crossing", "max_slope"} for method in refine_methods):
        for audio_path, (sr, y) in onset_audio_cache.items():
            envelope_cache[audio_path] = energy_envelope(
                y,
                sr,
                frame_length=args.onset_refine_energy_frame_length,
                hop_length=args.onset_refine_energy_hop_length,
            )

    summary_rows: list[dict[str, object]] = []
    expression_summary_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    trial_rows: list[dict[str, object]] = []
    onset_elapsed_total = 0.0
    verifier_elapsed_total = 0.0
    score_cache: dict[tuple[Path, int, int], dict[str, np.ndarray]] = {}

    for onset_algorithm in algorithms:
        candidates_by_audio: dict[Path, list[tuple[float, float]]] = {}
        for audio_path, (sr, y) in onset_audio_cache.items():
            start = time.perf_counter()
            times, novelty = compute_novelty(
                onset_algorithm,
                y,
                sr,
                frame_length=args.onset_frame_length,
                hop_length=args.onset_hop_length,
                fmin=args.onset_fmin,
                fmax=args.onset_fmax,
            )
            candidates_by_audio[audio_path] = peak_candidates(
                times,
                novelty,
                min_separation_s=args.min_separation_s,
                include_first=args.include_first,
                audio_duration_s=duration_by_audio[audio_path],
                peak_pick_mode=args.peak_pick_mode,
            )
            onset_elapsed_total += time.perf_counter() - start

        for window_s in windows:
            raw_assignments = candidate_assignments_by_item(
                by_audio,
                candidates_by_audio,
                assignment_method=args.candidate_assignment,
                window_s=window_s,
                time_prior_weight=args.time_prior_weight,
                novelty_weight=args.assignment_novelty_weight,
                miss_penalty=args.assignment_miss_penalty,
            )
            learned_offsets = {
                method: (
                    learned_selected_offset(
                        indexed_items,
                        candidates_by_audio,
                        window_s=window_s,
                        time_prior_weight=args.time_prior_weight,
                        max_abs_s=args.learned_offset_max_abs_s,
                    )
                    if method == "learned_offset"
                    else 0.0
                )
                for method in refine_methods
            }

            for refine_method in refine_methods:
                item_rows: list[dict[str, object]] = []
                local_trials: list[dict[str, object]] = []
                learned_offset_s = learned_offsets[refine_method]
                for item_index, item in indexed_items:
                    sr, y = verifier_audio_cache[item.audio_path]
                    raw_selected_time, selected_score = raw_assignments.get(item_index, (None, None))
                    selected_time, refine_shift_s, refine_status = refine_selected_time(
                        refine_method,
                        raw_selected_time,
                        audio_path=item.audio_path,
                        envelope_cache=envelope_cache,
                        duration_by_audio=duration_by_audio,
                        learned_offset_s=learned_offset_s,
                        lookback_s=args.onset_refine_lookback_s,
                        forward_s=args.onset_refine_forward_s,
                        crossing_ratio=args.onset_refine_crossing_ratio,
                    )
                    split = split_for_item(item)
                    expression_style = (item.metadata or {}).get("expression_style", "")
                    item_row: dict[str, object] = {
                        "onset_algorithm": onset_algorithm,
                        "peak_pick_mode": args.peak_pick_mode,
                        "candidate_assignment": args.candidate_assignment,
                        "onset_refine_method": refine_method,
                        "onset_preprocess": args.onset_preprocess,
                        "verifier_preprocess": args.verifier_preprocess,
                        "window_s": window_s,
                        "split": split,
                        "expression_style": expression_style,
                        "item_index": item_index,
                        "audio_path": str(item.audio_path),
                        "target_start_s": float(item.start_s),
                        "target_end_s": float(item.end_s) if item.end_s is not None else "",
                        "target_midi": int(item.target_midi),
                        "target_note": midi_to_note_name(int(item.target_midi)),
                        "time_prior_weight": args.time_prior_weight,
                        "assignment_novelty_weight": args.assignment_novelty_weight,
                        "assignment_miss_penalty": args.assignment_miss_penalty,
                        "learned_offset_s": learned_offset_s,
                        "raw_selected_time_s": "" if raw_selected_time is None else raw_selected_time,
                        "selected_time_s": "" if selected_time is None else selected_time,
                        "selected_score": "" if selected_score is None else selected_score,
                        "refine_shift_s": "" if raw_selected_time is None else refine_shift_s,
                        "refine_status": refine_status,
                        "timing_error_s": "" if selected_time is None else selected_time - float(item.start_s),
                    }
                    item_rows.append(item_row)
                    detail_rows.append(item_row)

                    if selected_time is None:
                        method_scores = {
                            method: np.full(len(candidate_midis), -np.inf, dtype=np.float64)
                            for method in verifier_methods
                        }
                    else:
                        clip_start_s = max(0.0, selected_time + args.pitch_delay_s)
                        clip_end_s = clip_start_s + args.pitch_duration_s
                        if item.end_s is not None and clip_start_s < float(item.end_s):
                            clip_end_s = min(clip_end_s, float(item.end_s))
                        if clip_end_s <= clip_start_s + 0.02:
                            clip_end_s = min(duration_by_audio[item.audio_path], clip_start_s + args.pitch_duration_s)
                        clip_start = int(round(clip_start_s * sr))
                        clip_end = int(round(clip_end_s * sr))
                        cache_key = (item.audio_path, clip_start, clip_end)
                        if cache_key not in score_cache:
                            clip = slice_audio(y, sr, clip_start_s, clip_end_s)
                            clip = trim_edges(clip, sr, args.pitch_trim_ms)
                            clip = center_crop(clip, args.pitch_center_ratio)
                            scores = score_clip(
                                clip,
                                sr,
                                candidate_midis=candidate_midis,
                                frame_length=args.verifier_frame_length,
                                hop_length=args.verifier_hop_length,
                                energy_threshold=args.verifier_energy_threshold,
                                fmin=args.pitch_fmin,
                                fmax=pitch_fmax,
                                methods=verifier_methods,
                            )
                            score_cache[cache_key] = scores.method_scores
                            verifier_elapsed_total += scores.elapsed_s
                        method_scores = score_cache[cache_key]

                    trial_targets = [("positive", "actual", int(item.target_midi))]
                    trial_targets.extend(("negative", label, midi) for label, midi in negative_targets(int(item.target_midi), args.midi_min, args.midi_max))
                    for verifier_method in verifier_methods:
                        scores = method_scores[verifier_method]
                        for label, negative_type, trial_midi in trial_targets:
                            margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                                np.asarray(scores, dtype=np.float64),
                                candidate_midis,
                                {trial_midi},
                            )
                            local_trials.append(
                                {
                                    "onset_algorithm": onset_algorithm,
                                    "peak_pick_mode": args.peak_pick_mode,
                                    "candidate_assignment": args.candidate_assignment,
                                    "onset_refine_method": refine_method,
                                    "verifier_method": verifier_method,
                                    "onset_preprocess": args.onset_preprocess,
                                    "verifier_preprocess": args.verifier_preprocess,
                                    "window_s": window_s,
                                    "split": split,
                                    "expression_style": expression_style,
                                    "item_index": item_index,
                                    "audio_path": str(item.audio_path),
                                    "target_midi": int(item.target_midi),
                                    "target_note": midi_to_note_name(int(item.target_midi)),
                                    "time_prior_weight": args.time_prior_weight,
                                    "assignment_novelty_weight": args.assignment_novelty_weight,
                                    "assignment_miss_penalty": args.assignment_miss_penalty,
                                    "learned_offset_s": learned_offset_s,
                                    "trial_midi": trial_midi,
                                    "trial_note": midi_to_note_name(trial_midi),
                                    "negative_type": negative_type,
                                    "positive": label == "positive",
                                    "margin": margin,
                                    "best_allowed_midi": best_allowed,
                                    "best_disallowed_midi": best_disallowed,
                                    "allowed_score": allowed_score,
                                    "disallowed_score": disallowed_score,
                                }
                            )
                trial_rows.extend(local_trials)

                for verifier_method in verifier_methods:
                    method_trials = [row for row in local_trials if row["verifier_method"] == verifier_method]
                    train_trials = [row for row in method_trials if row["split"] == "train"]
                    threshold_source_trials = train_trials if train_trials else method_trials
                    threshold_source_split = "train" if train_trials else "all"
                    threshold = best_threshold(threshold_source_trials)
                    for split in ("train", "test", "all"):
                        split_items = [row for row in item_rows if split == "all" or row["split"] == split]
                        split_trials = [row for row in method_trials if split == "all" or row["split"] == split]
                        positive_trials = [row for row in split_trials if row["positive"] is True]
                        timing = timing_metrics(split_items)
                        pitch = confusion(split_trials, threshold)
                        combined = combined_rates(split_items, positive_trials, threshold)
                        total_duration = sum(duration_by_audio.values())
                        total_elapsed = onset_elapsed_total + verifier_elapsed_total
                        summary_rows.append(
                            {
                                "onset_algorithm": onset_algorithm,
                                "peak_pick_mode": args.peak_pick_mode,
                                "candidate_assignment": args.candidate_assignment,
                                "onset_refine_method": refine_method,
                                "verifier_method": verifier_method,
                                "onset_preprocess": args.onset_preprocess,
                                "verifier_preprocess": args.verifier_preprocess,
                                "window_s": window_s,
                                "split": split,
                                "threshold_from_train": threshold,
                                "threshold_source_split": threshold_source_split,
                                "time_prior_weight": args.time_prior_weight,
                                "assignment_novelty_weight": args.assignment_novelty_weight,
                                "assignment_miss_penalty": args.assignment_miss_penalty,
                                "learned_offset_s": learned_offset_s,
                                "real_time_factor": total_duration / total_elapsed if total_elapsed > 0.0 else None,
                                **timing,
                                **pitch,
                                **combined,
                            }
                        )
                        for expression_style in sorted({str(row["expression_style"]) for row in split_items}):
                            expression_items = [row for row in split_items if str(row["expression_style"]) == expression_style]
                            expression_trials = [row for row in split_trials if str(row["expression_style"]) == expression_style]
                            expression_positive = [row for row in expression_trials if row["positive"] is True]
                            if not expression_items:
                                continue
                            expression_summary_rows.append(
                                {
                                    "onset_algorithm": onset_algorithm,
                                    "peak_pick_mode": args.peak_pick_mode,
                                    "candidate_assignment": args.candidate_assignment,
                                    "onset_refine_method": refine_method,
                                    "verifier_method": verifier_method,
                                    "onset_preprocess": args.onset_preprocess,
                                    "verifier_preprocess": args.verifier_preprocess,
                                    "window_s": window_s,
                                    "split": split,
                                    "expression_style": expression_style,
                                    "threshold_from_train": threshold,
                                    "threshold_source_split": threshold_source_split,
                                    "time_prior_weight": args.time_prior_weight,
                                    "assignment_novelty_weight": args.assignment_novelty_weight,
                                    "assignment_miss_penalty": args.assignment_miss_penalty,
                                    "learned_offset_s": learned_offset_s,
                                    **timing_metrics(expression_items),
                                    **confusion(expression_trials, threshold),
                                    **combined_rates(expression_items, expression_positive, threshold),
                                }
                            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "score_window_detail.csv", detail_rows)
    write_csv(args.out_dir / "score_window_trials.csv", trial_rows)
    write_csv(args.out_dir / "score_window_summary.csv", summary_rows)
    write_csv(args.out_dir / "score_window_by_expression.csv", expression_summary_rows)
    write_json(args.out_dir / "score_window_summary.json", summary_rows)
    print(format_summary(summary_rows))
    print(f"\nWrote score-window benchmark to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
