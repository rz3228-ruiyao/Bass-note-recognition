from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import read_audio, slice_audio, trim_edges
from bass_pitch.benchmark import ManifestItem, load_manifest, write_csv, write_json
from bass_pitch.notes import midi_to_frequency, midi_to_note_name, midi_to_pitch_class, note_name_to_midi, parse_pitch_class
from bass_pitch.verifier import margin_for_allowed_set, score_clip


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


def center_crop(y: np.ndarray, ratio: float) -> np.ndarray:
    if ratio <= 0.0 or ratio >= 1.0 or len(y) == 0:
        return y
    keep = max(1, int(round(len(y) * ratio)))
    start = max(0, (len(y) - keep) // 2)
    return np.ascontiguousarray(y[start : start + keep], dtype=np.float32)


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


def build_trial_rows(
    clip_rows: list[dict[str, object]],
    *,
    candidate_midis: tuple[int, ...],
    tasks: set[str],
    cm7_pitch_classes: set[int],
    cm7_absolute_midis: set[int],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    midi_min = min(candidate_midis)
    midi_max = max(candidate_midis)
    cm7_pc_midis = allowed_midis_for_pitch_classes(candidate_midis, cm7_pitch_classes)

    for clip in clip_rows:
        actual_midi = int(clip["target_midi"])
        split = str(clip["split"])
        for method in ("hps_margin", "harmonic_template", "combined_margin"):
            scores = clip[f"{method}_scores"]
            if not isinstance(scores, np.ndarray):
                continue

            if "exact" in tasks:
                trial_targets = [("positive", "actual", actual_midi)]
                trial_targets.extend(("negative", label, midi) for label, midi in negative_targets(actual_midi, midi_min, midi_max))
                for label, negative_type, target_midi in trial_targets:
                    margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                        scores,
                        candidate_midis,
                        {target_midi},
                    )
                    rows.append(
                        {
                            "task": "exact-current-target",
                            "method": method,
                            "split": split,
                            "audio_path": clip["audio_path"],
                            "target_midi": actual_midi,
                            "target_note": midi_to_note_name(actual_midi),
                            "trial_midi": target_midi,
                            "trial_note": midi_to_note_name(target_midi),
                            "negative_type": negative_type,
                            "positive": label == "positive",
                            "margin": margin,
                            "best_allowed_midi": best_allowed,
                            "best_disallowed_midi": best_disallowed,
                            "allowed_score": allowed_score,
                            "disallowed_score": disallowed_score,
                            "duration_s": clip["duration_s"],
                            "elapsed_s": clip["elapsed_s"],
                        }
                    )

            if "cm7-pc" in tasks:
                positive = actual_midi in cm7_pc_midis
                margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                    scores,
                    candidate_midis,
                    cm7_pc_midis,
                )
                rows.append(
                    {
                        "task": "cm7-pitch-class",
                        "method": method,
                        "split": split,
                        "audio_path": clip["audio_path"],
                        "target_midi": actual_midi,
                        "target_note": midi_to_note_name(actual_midi),
                        "trial_midi": "",
                        "trial_note": "",
                        "negative_type": "dataset",
                        "positive": positive,
                        "margin": margin,
                        "best_allowed_midi": best_allowed,
                        "best_disallowed_midi": best_disallowed,
                        "allowed_score": allowed_score,
                        "disallowed_score": disallowed_score,
                        "duration_s": clip["duration_s"],
                        "elapsed_s": clip["elapsed_s"],
                    }
                )

            if "cm7-abs" in tasks:
                positive = actual_midi in cm7_absolute_midis
                margin, best_allowed, best_disallowed, allowed_score, disallowed_score = margin_for_allowed_set(
                    scores,
                    candidate_midis,
                    cm7_absolute_midis,
                )
                rows.append(
                    {
                        "task": "cm7-absolute",
                        "method": method,
                        "split": split,
                        "audio_path": clip["audio_path"],
                        "target_midi": actual_midi,
                        "target_note": midi_to_note_name(actual_midi),
                        "trial_midi": "",
                        "trial_note": "",
                        "negative_type": "dataset",
                        "positive": positive,
                        "margin": margin,
                        "best_allowed_midi": best_allowed,
                        "best_disallowed_midi": best_disallowed,
                        "allowed_score": allowed_score,
                        "disallowed_score": disallowed_score,
                        "duration_s": clip["duration_s"],
                        "elapsed_s": clip["elapsed_s"],
                    }
                )
    return rows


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


def summarize_trials(trial_rows: list[dict[str, object]], clip_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    thresholds: dict[tuple[str, str], float] = {}
    threshold_sources: dict[tuple[str, str], str] = {}
    for task in sorted({str(row["task"]) for row in trial_rows}):
        for method in sorted({str(row["method"]) for row in trial_rows if row["task"] == task}):
            train_rows = [row for row in trial_rows if row["task"] == task and row["method"] == method and row["split"] == "train"]
            source_rows = train_rows if train_rows else [row for row in trial_rows if row["task"] == task and row["method"] == method]
            threshold_sources[(task, method)] = "train" if train_rows else "all"
            thresholds[(task, method)] = best_threshold(source_rows)

    clip_count_by_split: dict[str, int] = {}
    elapsed_by_split: dict[str, float] = {}
    duration_by_split: dict[str, float] = {}
    for clip in clip_rows:
        split = str(clip["split"])
        clip_count_by_split[split] = clip_count_by_split.get(split, 0) + 1
        elapsed_by_split[split] = elapsed_by_split.get(split, 0.0) + float(clip["elapsed_s"])
        duration_by_split[split] = duration_by_split.get(split, 0.0) + float(clip["duration_s"])

    summary: list[dict[str, object]] = []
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
                speed_splits = ["train", "test"] if split == "all" else [split]
                clip_count = sum(clip_count_by_split.get(name, 0) for name in speed_splits)
                elapsed = sum(elapsed_by_split.get(name, 0.0) for name in speed_splits)
                duration = sum(duration_by_split.get(name, 0.0) for name in speed_splits)
                summary.append(
                    {
                        "task": task,
                        "method": method,
                        "split": split,
                        "threshold_from_train": threshold,
                        "threshold_source_split": threshold_sources[(task, method)],
                        "clips": clip_count,
                        "real_time_factor": duration / elapsed if elapsed > 0.0 else None,
                        "mean_elapsed_ms_per_clip": 1000.0 * elapsed / clip_count if clip_count else None,
                        **metrics,
                    }
                )
    return summary


def format_summary(summary: list[dict[str, object]]) -> str:
    headers = ["task", "method", "split", "items", "pos", "bal_acc", "acc", "recall", "FAR", "FRR", "rt"]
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
                    str(row["items"]),
                    str(row["positive_items"]),
                    f"{100.0 * float(row['balanced_accuracy']):.2f}%",
                    f"{100.0 * float(row['accuracy']):.2f}%",
                    f"{100.0 * float(row['positive_recall']):.2f}%",
                    f"{100.0 * float(row['false_accept_rate']):.2f}%",
                    f"{100.0 * float(row['false_reject_rate']):.2f}%",
                    "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
                ]
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark target-conditioned pitch verification.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--midi-min", type=int, default=28)
    parser.add_argument("--midi-max", type=int, default=67)
    parser.add_argument("--tasks", default="exact,cm7-pc,cm7-abs")
    parser.add_argument("--cm7-pitch-classes", default="C,Eb,G,Bb")
    parser.add_argument("--cm7-absolute-midis", default="C2,Eb2,G2,Bb2")
    parser.add_argument("--target-sr", type=int, default=None)
    parser.add_argument("--trim-edges-ms", type=float, default=40.0)
    parser.add_argument("--stable-center-ratio", type=float, default=0.65)
    parser.add_argument("--frame-length", type=int, default=4096)
    parser.add_argument("--hop-length", type=int, default=1024)
    parser.add_argument("--energy-threshold", type=float, default=0.08)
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
    clip_rows: list[dict[str, object]] = []
    clip_score_rows: list[dict[str, object]] = []
    for index, item in enumerate(items):
        if item.audio_path not in audio_cache:
            audio_cache[item.audio_path] = read_audio(item.audio_path, target_sr=args.target_sr)
        sr, y_full = audio_cache[item.audio_path]
        y = slice_audio(y_full, sr, item.start_s, item.end_s)
        y = trim_edges(y, sr, args.trim_edges_ms)
        y = center_crop(y, args.stable_center_ratio)
        scores = score_clip(
            y,
            sr,
            candidate_midis=candidate_midis,
            frame_length=args.frame_length,
            hop_length=args.hop_length,
            energy_threshold=args.energy_threshold,
            fmin=args.fmin,
            fmax=fmax,
        )
        row = {
            "clip_index": index,
            "audio_path": str(item.audio_path),
            "split": split_for_item(item),
            "target_midi": int(item.target_midi),
            "target_note": midi_to_note_name(int(item.target_midi)),
            "duration_s": scores.duration_s,
            "elapsed_s": scores.elapsed_s,
            "voiced_frames": scores.voiced_frames,
            "hps_margin_scores": scores.method_scores["hps_margin"],
            "harmonic_template_scores": scores.method_scores["harmonic_template"],
            "combined_margin_scores": scores.method_scores["combined_margin"],
        }
        clip_rows.append(row)

        score_row: dict[str, object] = {
            "clip_index": index,
            "audio_path": str(item.audio_path),
            "split": row["split"],
            "target_midi": row["target_midi"],
            "target_note": row["target_note"],
            "duration_s": row["duration_s"],
            "elapsed_s": row["elapsed_s"],
            "voiced_frames": row["voiced_frames"],
        }
        for midi in candidate_midis:
            score_row[f"midi_{midi}_hps_margin"] = float(scores.method_scores["hps_margin"][midi - args.midi_min])
            score_row[f"midi_{midi}_harmonic_template"] = float(
                scores.method_scores["harmonic_template"][midi - args.midi_min]
            )
            score_row[f"midi_{midi}_combined_margin"] = float(scores.method_scores["combined_margin"][midi - args.midi_min])
        clip_score_rows.append(score_row)

    trial_rows = build_trial_rows(
        clip_rows,
        candidate_midis=candidate_midis,
        tasks=tasks,
        cm7_pitch_classes=parse_pitch_class_set(args.cm7_pitch_classes),
        cm7_absolute_midis=parse_midi_set(args.cm7_absolute_midis),
    )
    summary = summarize_trials(trial_rows, clip_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    public_trial_rows = []
    for row in trial_rows:
        public_trial_rows.append(
            {
                key: ("" if value is None else value)
                for key, value in row.items()
                if key not in {"hps_margin_scores", "harmonic_template_scores", "combined_margin_scores"}
            }
        )
    write_csv(args.out_dir / "verifier_trials.csv", public_trial_rows)
    write_csv(args.out_dir / "verifier_clip_scores.csv", clip_score_rows)
    write_csv(args.out_dir / "verifier_summary.csv", summary)
    write_json(args.out_dir / "verifier_summary.json", summary)

    print(format_summary(summary))
    print(f"\nWrote verifier benchmark to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
