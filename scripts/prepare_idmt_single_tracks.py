from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.notes import midi_to_note_name


def text(node: ET.Element, name: str, default: str = "") -> str:
    child = node.find(name)
    return default if child is None or child.text is None else child.text.strip()


def parse_annotation(xml_path: Path, root: Path) -> list[dict[str, object]]:
    tree = ET.parse(xml_path)
    doc = tree.getroot()
    audio_file = text(doc.find("globalParameter") or doc, "audioFileName", xml_path.with_suffix(".wav").name)
    rows: list[dict[str, object]] = []
    for event in doc.findall("./transcription/event"):
        midi = int(float(text(event, "pitch")))
        onset = float(text(event, "onsetSec"))
        offset = float(text(event, "offsetSec"))
        if offset <= onset:
            continue
        rows.append(
            {
                "audio_path": str(Path("audio") / audio_file),
                "midi": midi,
                "note": midi_to_note_name(midi),
                "start_s": f"{onset:.6f}",
                "end_s": f"{offset:.6f}",
                "track": xml_path.stem,
                "string_number": text(event, "stringNumber"),
                "fret_number": text(event, "fretNumber"),
                "excitation_style": text(event, "excitationStyle"),
                "expression_style": text(event, "expressionStyle"),
                "modulation_frequency": text(event, "modulationFrequency"),
                "modulation_frequency_range": text(event, "modulationFrequencyRange"),
            }
        )
    return rows


def write_manifest(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "audio_path",
        "midi",
        "note",
        "start_s",
        "end_s",
        "track",
        "string_number",
        "fret_number",
        "excitation_style",
        "expression_style",
        "modulation_frequency",
        "modulation_frequency_range",
    ]
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare IDMT-SMT-Bass-Single-Track note manifest.")
    parser.add_argument(
        "root",
        type=Path,
        default=Path("data/raw/IDMT-SMT-BASS-SINGLE-TRACKS"),
        nargs="?",
        help="Extracted IDMT-SMT-BASS-SINGLE-TRACKS root.",
    )
    parser.add_argument("--manifest", type=Path, default=Path("data/idmt_single_track_manifest.csv"))
    parser.add_argument("--min-duration-s", type=float, default=0.0)
    parser.add_argument("--normal-only", action="store_true", help="Keep only expression_style=NO.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for xml_path in sorted((args.root / "annotation").glob("*.xml")):
        for row in parse_annotation(xml_path, args.root):
            if float(row["end_s"]) - float(row["start_s"]) < args.min_duration_s:
                continue
            if args.normal_only and row["expression_style"] != "NO":
                continue
            rows.append(row)
    write_manifest(rows, args.manifest)
    print(f"Wrote {len(rows)} events to {args.manifest.resolve()}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
