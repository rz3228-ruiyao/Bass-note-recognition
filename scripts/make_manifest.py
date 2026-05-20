from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.notes import midi_to_pitch_class, midi_to_note_name, note_name_to_midi


NOTE_IN_NAME_RE = re.compile(r"(?<![A-Za-z])([A-Ga-g])([#b]?)[_ -]?(-?\d)(?!\d)")
MIDI_IN_NAME_RE = re.compile(r"(?:midi|note|pitch)[_ -]?(\d{1,3})", re.IGNORECASE)
STRING_FRET_RE = re.compile(
    r"(?:string|str|s)[_ -]?([1-4]).*?(?:fret|fr|f)[_ -]?(\d{1,2})",
    re.IGNORECASE,
)

BASS_TUNING_LOWEST_FIRST = {1: 28, 2: 33, 3: 38, 4: 43}
BASS_TUNING_HIGHEST_FIRST = {1: 43, 2: 38, 3: 33, 4: 28}


def parse_label_from_filename(path: Path, string_numbering: str = "lowest-first") -> int | None:
    stem = path.stem
    midi_match = MIDI_IN_NAME_RE.search(stem)
    if midi_match:
        return int(midi_match.group(1))

    note_match = NOTE_IN_NAME_RE.search(stem)
    if note_match:
        step, accidental, octave = note_match.groups()
        return note_name_to_midi(f"{step.upper()}{accidental}{octave}")

    sf_match = STRING_FRET_RE.search(stem)
    if sf_match:
        string_number = int(sf_match.group(1))
        fret = int(sf_match.group(2))
        tuning = BASS_TUNING_LOWEST_FIRST if string_numbering == "lowest-first" else BASS_TUNING_HIGHEST_FIRST
        return tuning[string_number] + fret

    return None


def write_manifest(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["audio_path", "midi", "note", "pitch_class", "start_s", "end_s", "source"]
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def make_filename_manifest(root: Path, output: Path, string_numbering: str) -> int:
    rows: list[dict[str, object]] = []
    for wav in sorted(root.rglob("*.wav")):
        midi = parse_label_from_filename(wav, string_numbering=string_numbering)
        if midi is None:
            continue
        rows.append(
            {
                "audio_path": str(wav.relative_to(root)),
                "midi": midi,
                "note": midi_to_note_name(midi),
                "pitch_class": midi_to_pitch_class(midi),
                "source": "filename",
            }
        )
    write_manifest(rows, output)
    return len(rows)


def strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def child_text(element: ET.Element, name: str, default: str | None = None) -> str | None:
    for child in element:
        if strip_namespace(child.tag) == name:
            return child.text
    return default


def find_children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if strip_namespace(child.tag) == name]


def parse_musicxml_notes(xml_path: Path) -> list[tuple[float, float, int]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    divisions = 1.0
    tempo = 120.0
    quarter_s = 60.0 / tempo
    time_s = 0.0
    notes: list[tuple[float, float, int]] = []

    parts = [node for node in root.iter() if strip_namespace(node.tag) == "part"]
    if not parts:
        return notes

    for measure in [node for node in parts[0] if strip_namespace(node.tag) == "measure"]:
        for node in measure:
            tag = strip_namespace(node.tag)
            if tag == "attributes":
                divisions_text = child_text(node, "divisions")
                if divisions_text:
                    divisions = float(divisions_text)
            elif tag == "direction":
                for sub in node.iter():
                    if strip_namespace(sub.tag) == "sound" and "tempo" in sub.attrib:
                        tempo = float(sub.attrib["tempo"])
                        quarter_s = 60.0 / tempo
            elif tag == "sound" and "tempo" in node.attrib:
                tempo = float(node.attrib["tempo"])
                quarter_s = 60.0 / tempo
            elif tag == "note":
                duration_divisions = float(child_text(node, "duration", "0") or 0.0)
                duration_s = duration_divisions / divisions * quarter_s if divisions else 0.0
                is_chord = any(strip_namespace(child.tag) == "chord" for child in node)
                is_rest = any(strip_namespace(child.tag) == "rest" for child in node)
                if not is_rest:
                    pitch_nodes = find_children(node, "pitch")
                    if pitch_nodes:
                        pitch = pitch_nodes[0]
                        step = child_text(pitch, "step", "C") or "C"
                        alter = int(float(child_text(pitch, "alter", "0") or 0))
                        octave = int(child_text(pitch, "octave", "4") or 4)
                        accidental = "#" if alter == 1 else "b" if alter == -1 else ""
                        midi = note_name_to_midi(f"{step}{accidental}{octave}")
                        notes.append((time_s, time_s + duration_s, midi))
                if not is_chord:
                    time_s += duration_s
    return notes


def make_musicxml_manifest(root: Path, output: Path) -> int:
    wavs_by_stem = {wav.stem: wav for wav in root.rglob("*.wav")}
    rows: list[dict[str, object]] = []
    for xml_path in sorted(list(root.rglob("*.xml")) + list(root.rglob("*.musicxml"))):
        wav = wavs_by_stem.get(xml_path.stem)
        if wav is None:
            continue
        for start_s, end_s, midi in parse_musicxml_notes(xml_path):
            rows.append(
                {
                    "audio_path": str(wav.relative_to(root)),
                    "midi": midi,
                    "note": midi_to_note_name(midi),
                    "pitch_class": midi_to_pitch_class(midi),
                    "start_s": f"{start_s:.6f}",
                    "end_s": f"{end_s:.6f}",
                    "source": str(xml_path.relative_to(root)),
                }
            )
    write_manifest(rows, output)
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create benchmark manifests from bass datasets.")
    parser.add_argument("root", type=Path, help="Extracted dataset root.")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.csv"), help="Manifest CSV to write.")
    parser.add_argument(
        "--mode",
        choices=["filename", "musicxml"],
        default="filename",
        help="filename: parse labels from WAV names. musicxml: parse note onsets/pitches from MusicXML.",
    )
    parser.add_argument(
        "--string-numbering",
        choices=["lowest-first", "highest-first"],
        default="lowest-first",
        help="Used only when filename labels expose string/fret instead of note names.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "filename":
        count = make_filename_manifest(args.root, args.output, args.string_numbering)
    else:
        count = make_musicxml_manifest(args.root, args.output)
    print(f"Wrote {count} rows to {args.output.resolve()}")
    if count == 0:
        print("No labels were found. Create a CSV manually with audio_path plus midi/note/frequency_hz/pitch_class.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
