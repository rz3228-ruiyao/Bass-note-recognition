"""Conversions between frequency, MIDI pitch, and 12-TET pitch classes."""

from __future__ import annotations

import math
import re

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_TO_SHARP = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}
NOTE_TO_PC = {name: i for i, name in enumerate(NOTE_NAMES_SHARP)}
NOTE_TO_PC.update({flat: NOTE_TO_PC[sharp] for flat, sharp in FLAT_TO_SHARP.items()})

NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")


def midi_to_frequency(midi: float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def frequency_to_midi(frequency_hz: float) -> float:
    if frequency_hz <= 0 or not math.isfinite(frequency_hz):
        raise ValueError(f"Frequency must be positive and finite, got {frequency_hz!r}")
    return 69.0 + 12.0 * math.log2(float(frequency_hz) / 440.0)


def frequency_to_nearest_midi(frequency_hz: float) -> int:
    return int(round(frequency_to_midi(frequency_hz)))


def midi_to_pitch_class(midi: int | float) -> int:
    return int(round(midi)) % 12


def pitch_class_to_name(pitch_class: int) -> str:
    return NOTE_NAMES_SHARP[int(pitch_class) % 12]


def frequency_to_pitch_class(frequency_hz: float) -> int:
    return midi_to_pitch_class(frequency_to_nearest_midi(frequency_hz))


def midi_to_note_name(midi: int | float) -> str:
    rounded = int(round(midi))
    octave = rounded // 12 - 1
    return f"{pitch_class_to_name(rounded)}{octave}"


def note_name_to_midi(note_name: str) -> int:
    cleaned = note_name.strip().replace("♯", "#").replace("♭", "b")
    match = NOTE_RE.match(cleaned)
    if not match:
        raise ValueError(f"Invalid note name {note_name!r}; expected examples like E1, F#2, Bb1.")
    step, accidental, octave_text = match.groups()
    spelling = step.upper() + accidental
    if spelling not in NOTE_TO_PC:
        raise ValueError(f"Unsupported note spelling {note_name!r}.")
    return NOTE_TO_PC[spelling] + 12 * (int(octave_text) + 1)


def parse_pitch_class(value: str | int | float) -> int:
    if isinstance(value, (int, float)):
        return int(value) % 12
    cleaned = str(value).strip()
    if cleaned == "":
        raise ValueError("Empty pitch class")
    if cleaned.lstrip("-").isdigit():
        return int(cleaned) % 12
    try:
        return note_name_to_midi(cleaned) % 12
    except ValueError:
        spelling = cleaned[0].upper() + cleaned[1:].replace("♯", "#").replace("♭", "b")
        if spelling in NOTE_TO_PC:
            return NOTE_TO_PC[spelling]
    raise ValueError(f"Cannot parse pitch class from {value!r}.")
