"""Benchmark orchestration for annotated bass pitch-class recognition."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
import time

import numpy as np

from .algorithms import ALGORITHMS, estimate_clip_pitch
from .audio import loop_stable_region, read_audio, slice_audio, trim_edges
from .notes import (
    frequency_to_midi,
    frequency_to_nearest_midi,
    frequency_to_pitch_class,
    midi_to_pitch_class,
    midi_to_note_name,
    note_name_to_midi,
    parse_pitch_class,
    pitch_class_to_name,
)


@dataclass
class ManifestItem:
    audio_path: Path
    target_pitch_class: int
    target_midi: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    metadata: dict[str, str] | None = None


def _first_present(row: dict[str, str], names: list[str]) -> str | None:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def _parse_float_or_none(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def load_manifest(path: str | Path, dataset_root: str | Path | None = None) -> list[ManifestItem]:
    manifest_path = Path(path)
    root = Path(dataset_root) if dataset_root is not None else manifest_path.parent
    items: list[ManifestItem] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Manifest {manifest_path} has no header.")
        for row in reader:
            audio_value = _first_present(row, ["audio_path", "path", "file", "filename", "wav"])
            if audio_value is None:
                raise ValueError("Manifest needs an audio_path/path/file/filename/wav column.")
            audio_path = Path(audio_value)
            if not audio_path.is_absolute():
                audio_path = root / audio_path

            midi_value = _first_present(row, ["midi", "target_midi", "note_midi"])
            note_value = _first_present(row, ["note", "target_note", "note_name"])
            freq_value = _first_present(row, ["frequency_hz", "freq_hz", "f0_hz"])
            pc_value = _first_present(row, ["pitch_class", "target_pitch_class", "pc"])

            target_midi: int | None = None
            if midi_value is not None:
                target_midi = int(round(float(midi_value)))
                target_pc = midi_to_pitch_class(target_midi)
            elif note_value is not None:
                target_midi = note_name_to_midi(note_value)
                target_pc = midi_to_pitch_class(target_midi)
            elif freq_value is not None:
                target_midi = frequency_to_nearest_midi(float(freq_value))
                target_pc = midi_to_pitch_class(target_midi)
            elif pc_value is not None:
                target_pc = parse_pitch_class(pc_value)
            else:
                raise ValueError("Manifest needs one of midi, note, frequency_hz, or pitch_class.")

            items.append(
                ManifestItem(
                    audio_path=audio_path,
                    target_pitch_class=target_pc,
                    target_midi=target_midi,
                    start_s=_parse_float_or_none(_first_present(row, ["start", "start_s", "onset", "onset_s"])),
                    end_s=_parse_float_or_none(_first_present(row, ["end", "end_s", "offset", "offset_s"])),
                    metadata={k: v for k, v in row.items() if k not in {"audio_path", "path", "file", "filename"}},
                )
            )
    return items


def run_benchmark(
    items: list[ManifestItem],
    algorithms: list[str],
    *,
    limit: int | None = None,
    fmin: float = 35.0,
    fmax: float = 250.0,
    frame_length: int | None = None,
    hop_length: int = 1024,
    trim_edges_ms: float = 40.0,
    loop_stable_min_duration_s: float = 0.0,
    loop_stable_ratio: float = 0.55,
    loop_stable_crossfade_ms: float = 6.0,
    target_sr: int | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if limit is not None:
        items = items[:limit]
    if not items:
        raise ValueError("No benchmark items.")

    results: list[dict[str, object]] = []

    audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    for item in items:
        if item.audio_path not in audio_cache:
            audio_cache[item.audio_path] = read_audio(item.audio_path, target_sr=target_sr)
        sr, y_full = audio_cache[item.audio_path]
        y = slice_audio(y_full, sr, item.start_s, item.end_s)
        y = trim_edges(y, sr, trim_edges_ms)
        original_duration_s = len(y) / sr if sr else 0.0
        if loop_stable_min_duration_s > 0:
            y = loop_stable_region(
                y,
                sr,
                min_duration_s=loop_stable_min_duration_s,
                stable_ratio=loop_stable_ratio,
                crossfade_ms=loop_stable_crossfade_ms,
            )
        duration_s = len(y) / sr if sr else 0.0

        for algorithm in algorithms:
            if algorithm not in ALGORITHMS:
                raise KeyError(f"Unknown algorithm {algorithm!r}.")
            start = time.perf_counter()
            try:
                frequency_hz, frame_f0s = estimate_clip_pitch(
                    y,
                    sr,
                    algorithm,
                    fmin=fmin,
                    fmax=fmax,
                    frame_length=frame_length,
                    hop_length=hop_length,
                )
                error = None
            except ImportError as exc:
                frequency_hz = float("nan")
                frame_f0s = np.zeros(0, dtype=np.float32)
                error = f"missing dependency: {exc.name or exc}"
            elapsed_s = time.perf_counter() - start

            if np.isfinite(frequency_hz):
                predicted_midi_float = frequency_to_midi(float(frequency_hz))
                predicted_midi = frequency_to_nearest_midi(float(frequency_hz))
                predicted_pc = midi_to_pitch_class(predicted_midi)
                predicted_note = midi_to_note_name(predicted_midi)
            else:
                predicted_midi_float = None
                predicted_midi = None
                predicted_pc = None
                predicted_note = ""

            correct_pc = predicted_pc == item.target_pitch_class
            exact_midi = (
                item.target_midi is not None and predicted_midi is not None and predicted_midi == item.target_midi
            )
            cents_error = (
                100.0 * (float(predicted_midi_float) - float(item.target_midi))
                if predicted_midi_float is not None and item.target_midi is not None
                else None
            )
            abs_cents_error = abs(cents_error) if cents_error is not None else None
            within_25_cents = abs_cents_error is not None and abs_cents_error <= 25.0
            within_50_cents = abs_cents_error is not None and abs_cents_error <= 50.0
            results.append(
                {
                    "algorithm": algorithm,
                    "audio_path": str(item.audio_path),
                    "start_s": item.start_s,
                    "end_s": item.end_s,
                    "duration_s": duration_s,
                    "original_duration_s": original_duration_s,
                    "loop_stable_min_duration_s": loop_stable_min_duration_s,
                    "target_pitch_class": item.target_pitch_class,
                    "target_pitch_class_name": pitch_class_to_name(item.target_pitch_class),
                    "target_midi": item.target_midi,
                    "target_note": midi_to_note_name(item.target_midi) if item.target_midi is not None else "",
                    "predicted_frequency_hz": frequency_hz,
                    "predicted_midi_float": predicted_midi_float,
                    "predicted_midi": predicted_midi,
                    "predicted_note": predicted_note,
                    "predicted_pitch_class": predicted_pc,
                    "predicted_pitch_class_name": pitch_class_to_name(predicted_pc) if predicted_pc is not None else "",
                    "pitch_class_correct": bool(correct_pc),
                    "exact_midi_correct": bool(exact_midi),
                    "cents_error": cents_error,
                    "abs_cents_error": abs_cents_error,
                    "within_25_cents": bool(within_25_cents),
                    "within_50_cents": bool(within_50_cents),
                    "elapsed_s": elapsed_s,
                    "real_time_factor": duration_s / elapsed_s if elapsed_s > 0 else float("inf"),
                    "voiced_frame_count": int(np.sum(np.isfinite(frame_f0s))),
                    "error": error or "",
                }
            )

    summary = summarize_results(results)
    return results, summary


def summarize_results(results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_algorithm: dict[str, list[dict[str, object]]] = {}
    for row in results:
        by_algorithm.setdefault(str(row["algorithm"]), []).append(row)

    summary: list[dict[str, object]] = []
    for algorithm, rows in by_algorithm.items():
        successes = [row for row in rows if not row.get("error")]
        n = len(rows)
        valid = len(successes)
        pc_correct = sum(1 for row in successes if row["pitch_class_correct"])
        exact_midi_known = [row for row in successes if row["target_midi"] is not None]
        exact_midi_correct = sum(1 for row in exact_midi_known if row["exact_midi_correct"])
        cents_known = [row for row in exact_midi_known if row["abs_cents_error"] is not None]
        within_25_cents = sum(1 for row in exact_midi_known if row["within_25_cents"])
        within_50_cents = sum(1 for row in exact_midi_known if row["within_50_cents"])
        abs_cents = [float(row["abs_cents_error"]) for row in cents_known]
        elapsed = [float(row["elapsed_s"]) for row in successes]
        durations = [float(row["duration_s"]) for row in successes]
        summary.append(
            {
                "algorithm": algorithm,
                "items": n,
                "valid_items": valid,
                "pitch_class_accuracy": pc_correct / valid if valid else 0.0,
                "exact_midi_accuracy": exact_midi_correct / len(exact_midi_known) if exact_midi_known else None,
                "within_25_cents_accuracy": within_25_cents / len(exact_midi_known) if exact_midi_known else None,
                "within_50_cents_accuracy": within_50_cents / len(exact_midi_known) if exact_midi_known else None,
                "median_abs_cents_error": float(np.median(abs_cents)) if abs_cents else None,
                "mean_abs_cents_error": float(np.mean(abs_cents)) if abs_cents else None,
                "mean_elapsed_ms": 1000.0 * float(np.mean(elapsed)) if elapsed else None,
                "median_elapsed_ms": 1000.0 * float(np.median(elapsed)) if elapsed else None,
                "clips_per_second": valid / float(np.sum(elapsed)) if elapsed and np.sum(elapsed) > 0 else None,
                "real_time_factor": float(np.sum(durations)) / float(np.sum(elapsed))
                if elapsed and np.sum(elapsed) > 0
                else None,
                "errors": n - valid,
            }
        )
    return summary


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


def write_json(path: str | Path, data: object) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def format_summary_table(summary: list[dict[str, object]]) -> str:
    headers = [
        "algorithm",
        "items",
        "exact_acc",
        "cents25_acc",
        "cents50_acc",
        "med_abs_c",
        "pc_acc",
        "median_ms",
        "clips_s",
        "rt_factor",
        "errors",
    ]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in summary:
        exact = row["exact_midi_accuracy"]
        cents25 = row["within_25_cents_accuracy"]
        cents50 = row["within_50_cents_accuracy"]
        median_cents = row["median_abs_cents_error"]
        line = [
            str(row["algorithm"]),
            str(row["valid_items"]),
            "" if exact is None else f"{100.0 * float(exact):.2f}%",
            "" if cents25 is None else f"{100.0 * float(cents25):.2f}%",
            "" if cents50 is None else f"{100.0 * float(cents50):.2f}%",
            "" if median_cents is None else f"{float(median_cents):.1f}",
            f"{100.0 * float(row['pitch_class_accuracy']):.2f}%",
            "" if row["median_elapsed_ms"] is None else f"{float(row['median_elapsed_ms']):.2f}",
            "" if row["clips_per_second"] is None else f"{float(row['clips_per_second']):.2f}",
            "" if row["real_time_factor"] is None else f"{float(row['real_time_factor']):.2f}x",
            str(row["errors"]),
        ]
        lines.append(" | ".join(line))
    return "\n".join(lines)
