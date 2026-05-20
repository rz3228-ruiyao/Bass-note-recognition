from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.notes import midi_to_pitch_class, note_name_to_midi, parse_pitch_class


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


def parse_optional_midi(value: object) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "none":
        return None
    return int(round(float(text)))


def is_positive(midi: int | None, task: str, pitch_classes: set[int], midis: set[int]) -> bool | None:
    if midi is None:
        return None
    if task == "pitch-class":
        return midi_to_pitch_class(midi) in pitch_classes
    if task == "absolute-midi":
        return int(midi) in midis
    raise ValueError(f"Unsupported task {task!r}")


def evaluate_rows(
    rows: list[dict[str, str]],
    *,
    source: str,
    task: str,
    pitch_classes: set[int],
    midis: set[int],
) -> list[dict[str, object]]:
    by_algorithm: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_algorithm.setdefault(row["algorithm"], []).append(row)

    summary: list[dict[str, object]] = []
    for algorithm, alg_rows in sorted(by_algorithm.items()):
        tp = fp = fn = tn = unknown = 0
        for row in alg_rows:
            target_midi = parse_optional_midi(row.get("target_midi"))
            target_positive = is_positive(target_midi, task, pitch_classes, midis)
            if target_positive is None:
                unknown += 1
                continue

            if source == "continuous" and row.get("matched") != "True":
                predicted_midi = None
            else:
                predicted_midi = parse_optional_midi(row.get("predicted_midi"))
            predicted_positive = is_positive(predicted_midi, task, pitch_classes, midis)
            if predicted_positive is None:
                predicted_positive = False

            if target_positive and predicted_positive:
                tp += 1
            elif target_positive and not predicted_positive:
                fn += 1
            elif not target_positive and predicted_positive:
                fp += 1
            else:
                tn += 1

        items = tp + fp + fn + tn
        positive_items = tp + fn
        negative_items = fp + tn
        summary.append(
            {
                "algorithm": algorithm,
                "task": task,
                "source": source,
                "items": items,
                "positive_items": positive_items,
                "negative_items": negative_items,
                "accuracy": (tp + tn) / items if items else 0.0,
                "positive_precision": tp / (tp + fp) if tp + fp else 0.0,
                "positive_recall": tp / positive_items if positive_items else 0.0,
                "negative_precision": tn / (tn + fn) if tn + fn else 0.0,
                "negative_recall": tn / negative_items if negative_items else 0.0,
                "false_accept_rate": fp / negative_items if negative_items else 0.0,
                "false_reject_rate": fn / positive_items if positive_items else 0.0,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "unknown": unknown,
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_summary(summary: list[dict[str, object]]) -> str:
    headers = ["algorithm", "items", "pos", "acc", "precision", "recall", "FAR", "FRR", "tp/fp/fn/tn"]
    lines = [" | ".join(headers), " | ".join(["---"] * len(headers))]
    for row in summary:
        lines.append(
            " | ".join(
                [
                    str(row["algorithm"]),
                    str(row["items"]),
                    str(row["positive_items"]),
                    f"{100.0 * float(row['accuracy']):.2f}%",
                    f"{100.0 * float(row['positive_precision']):.2f}%",
                    f"{100.0 * float(row['positive_recall']):.2f}%",
                    f"{100.0 * float(row['false_accept_rate']):.2f}%",
                    f"{100.0 * float(row['false_reject_rate']):.2f}%",
                    f"{row['tp']}/{row['fp']}/{row['fn']}/{row['tn']}",
                ]
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pitch-class or absolute-MIDI whitelist membership.")
    parser.add_argument("input_csv", type=Path, help="pitch_benchmark_detail.csv or continuous_matches.csv")
    parser.add_argument("--source", choices=["segment", "continuous"], required=True)
    parser.add_argument("--task", choices=["pitch-class", "absolute-midi"], required=True)
    parser.add_argument("--pitch-classes", default="C,Eb,G,Bb", help="For pitch-class task, e.g. C,Eb,G,Bb")
    parser.add_argument("--midis", default="C2,Eb2,G2,Bb2", help="For absolute-midi task, e.g. C2,Eb2,G2,Bb2")
    parser.add_argument("--algorithms", default="", help="Optional comma-separated algorithm filter.")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.input_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.algorithms.strip():
        allowed = set(parse_csv_list(args.algorithms))
        rows = [row for row in rows if row.get("algorithm") in allowed]

    summary = evaluate_rows(
        rows,
        source=args.source,
        task=args.task,
        pitch_classes=parse_pitch_class_set(args.pitch_classes),
        midis=parse_midi_set(args.midis),
    )
    write_csv(args.out, summary)
    print(format_summary(summary))
    print(f"\nWrote membership benchmark to {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
