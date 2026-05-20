from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.notes import midi_to_note_name, note_name_to_midi


def parse_tuning(value: str) -> list[int]:
    midis: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            midis.append(int(token))
        except ValueError:
            midis.append(note_name_to_midi(token))
    if not midis:
        raise ValueError("Tuning must include at least one note.")
    return midis


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a line-in bass capture manifest.")
    parser.add_argument("--out", type=Path, default=ROOT / "data/line_in_capture_plan.csv")
    parser.add_argument("--audio-path", default="data/line_in/take01.wav")
    parser.add_argument("--tuning", default="E1,A1,D2,G2")
    parser.add_argument("--max-fret", type=int, default=12)
    parser.add_argument("--takes", type=int, default=2)
    parser.add_argument("--count-in-s", type=float, default=3.0)
    parser.add_argument("--interval-s", type=float, default=1.2)
    parser.add_argument("--duration-s", type=float, default=0.75)
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=20260519)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    open_midis = parse_tuning(args.tuning)
    base_rows: list[dict[str, object]] = []
    for string_index, open_midi in enumerate(open_midis, start=1):
        for fret in range(args.max_fret + 1):
            midi = open_midi + fret
            base_rows.append(
                {
                    "string_number": string_index,
                    "open_note": midi_to_note_name(open_midi),
                    "open_midi": open_midi,
                    "fret_number": fret,
                    "midi": midi,
                    "note": midi_to_note_name(midi),
                }
            )

    rng = random.Random(args.seed)
    rows: list[dict[str, object]] = []
    sequence_index = 0
    for take in range(1, args.takes + 1):
        take_rows = [row.copy() for row in base_rows]
        if args.randomize:
            rng.shuffle(take_rows)
        for row in take_rows:
            start_s = args.count_in_s + sequence_index * args.interval_s
            rows.append(
                {
                    "audio_path": args.audio_path,
                    "midi": row["midi"],
                    "note": row["note"],
                    "start_s": f"{start_s:.6f}",
                    "end_s": f"{start_s + args.duration_s:.6f}",
                    "sequence_index": sequence_index,
                    "take": take,
                    "string_number": row["string_number"],
                    "open_note": row["open_note"],
                    "open_midi": row["open_midi"],
                    "fret_number": row["fret_number"],
                    "capture_prompt": f"take {take}: string {row['string_number']} fret {row['fret_number']} {row['note']}",
                }
            )
            sequence_index += 1

    write_csv(args.out, rows)
    total_duration = args.count_in_s + max(0, len(rows) - 1) * args.interval_s + args.duration_s
    print(f"wrote {len(rows)} rows to {args.out.resolve()}")
    print(f"expected recording duration: {total_duration:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
