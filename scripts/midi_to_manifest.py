from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.notes import midi_to_note_name


@dataclass(frozen=True)
class TrackInfo:
    index: int
    name: str
    note_count: int
    programs: tuple[int, ...]
    channels: tuple[int, ...]
    min_midi: int | None
    max_midi: int | None


@dataclass(frozen=True)
class MidiNote:
    track_index: int
    track_name: str
    channel: int
    midi: int
    velocity: int
    start_tick: int
    end_tick: int
    start_s: float
    end_s: float


def import_mido():
    try:
        import mido
    except ImportError as exc:
        raise ImportError("MIDI import needs mido: python -m pip install mido") from exc
    return mido


def tempo_events(mid) -> list[tuple[int, int]]:
    events = [(0, 500000)]
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                events.append((tick, int(msg.tempo)))
    events.sort(key=lambda row: row[0])
    deduped: list[tuple[int, int]] = []
    for tick, tempo in events:
        if deduped and deduped[-1][0] == tick:
            deduped[-1] = (tick, tempo)
        else:
            deduped.append((tick, tempo))
    return deduped


def tick_to_seconds_fn(mid):
    tempos = tempo_events(mid)
    ticks_per_beat = mid.ticks_per_beat
    segments: list[tuple[int, float, int]] = []
    current_tick = tempos[0][0]
    current_seconds = 0.0
    current_tempo = tempos[0][1]
    segments.append((current_tick, current_seconds, current_tempo))
    for tick, tempo in tempos[1:]:
        if tick > current_tick:
            current_seconds += (tick - current_tick) * current_tempo / ticks_per_beat / 1_000_000.0
            current_tick = tick
        current_tempo = tempo
        segments.append((current_tick, current_seconds, current_tempo))

    def tick_to_seconds(tick: int) -> float:
        segment_tick, segment_seconds, segment_tempo = segments[0]
        for candidate in segments:
            if candidate[0] <= tick:
                segment_tick, segment_seconds, segment_tempo = candidate
            else:
                break
        return segment_seconds + (tick - segment_tick) * segment_tempo / ticks_per_beat / 1_000_000.0

    return tick_to_seconds


def track_name(track) -> str:
    names: list[str] = []
    for msg in track:
        if msg.type in {"track_name", "instrument_name"}:
            names.append(str(getattr(msg, "name", "")))
    return " / ".join(name for name in names if name).strip()


def scan_track(index: int, track) -> TrackInfo:
    name = track_name(track)
    programs: set[int] = set()
    channels: set[int] = set()
    note_count = 0
    min_midi: int | None = None
    max_midi: int | None = None
    for msg in track:
        if msg.type == "program_change":
            programs.add(int(msg.program))
            channels.add(int(msg.channel))
        elif msg.type == "note_on" and msg.velocity > 0:
            note_count += 1
            channels.add(int(msg.channel))
            min_midi = int(msg.note) if min_midi is None else min(min_midi, int(msg.note))
            max_midi = int(msg.note) if max_midi is None else max(max_midi, int(msg.note))
        elif msg.type in {"note_off", "note_on"} and hasattr(msg, "channel"):
            channels.add(int(msg.channel))
    return TrackInfo(
        index=index,
        name=name,
        note_count=note_count,
        programs=tuple(sorted(programs)),
        channels=tuple(sorted(channels)),
        min_midi=min_midi,
        max_midi=max_midi,
    )


def choose_track(infos: list[TrackInfo], track_index: int | None, track_name_contains: str | None) -> int:
    if track_index is not None:
        return track_index
    candidates = infos
    if track_name_contains:
        needle = track_name_contains.casefold()
        candidates = [info for info in infos if needle in info.name.casefold()]
        if not candidates:
            raise ValueError(f"No MIDI track name contains {track_name_contains!r}.")
    candidates = [info for info in candidates if info.note_count > 0]
    if not candidates:
        raise ValueError("No MIDI track with note events was found.")
    return max(candidates, key=lambda info: info.note_count).index


def parse_notes(mid, *, track_index: int, channel: int | None) -> list[MidiNote]:
    tick_to_seconds = tick_to_seconds_fn(mid)
    track = mid.tracks[track_index]
    name = track_name(track)
    tick = 0
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    notes: list[MidiNote] = []
    for msg in track:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            if channel is None or int(msg.channel) == channel:
                active.setdefault((int(msg.channel), int(msg.note)), []).append((tick, int(msg.velocity)))
        elif msg.type in {"note_off", "note_on"} and hasattr(msg, "note"):
            if channel is not None and int(msg.channel) != channel:
                continue
            key = (int(msg.channel), int(msg.note))
            starts = active.get(key)
            if not starts:
                continue
            start_tick, velocity = starts.pop(0)
            if not starts:
                active.pop(key, None)
            if tick <= start_tick:
                continue
            notes.append(
                MidiNote(
                    track_index=track_index,
                    track_name=name,
                    channel=int(msg.channel),
                    midi=int(msg.note),
                    velocity=velocity,
                    start_tick=start_tick,
                    end_tick=tick,
                    start_s=tick_to_seconds(start_tick),
                    end_s=tick_to_seconds(tick),
                )
            )
    return sorted(notes, key=lambda note: (note.start_s, note.end_s, note.midi))


def max_polyphony(notes: list[MidiNote]) -> int:
    events: list[tuple[float, int]] = []
    for note in notes:
        events.append((note.start_s, 1))
        events.append((note.end_s, -1))
    active = 0
    maximum = 0
    for _, delta in sorted(events, key=lambda row: (row[0], row[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(len(values) - 1, lo + 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a MIDI bass track to a benchmark manifest.")
    parser.add_argument("midi", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio-path", required=True, help="Audio file that will be recorded for this score.")
    parser.add_argument("--track-index", type=int, default=None)
    parser.add_argument("--track-name-contains", default=None)
    parser.add_argument("--channel", type=int, default=None)
    parser.add_argument("--time-offset-s", type=float, default=0.0, help="Add this to all MIDI note times to match the recorded WAV.")
    parser.add_argument("--transpose", type=int, default=0)
    parser.add_argument("--min-duration-s", type=float, default=0.02)
    parser.add_argument("--list-tracks", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mido = import_mido()
    mid = mido.MidiFile(args.midi)
    infos = [scan_track(index, track) for index, track in enumerate(mid.tracks)]
    if args.list_tracks:
        for info in infos:
            print(
                f"track={info.index} name={info.name!r} notes={info.note_count} "
                f"programs={list(info.programs)} channels={list(info.channels)} "
                f"range={None if info.min_midi is None else (info.min_midi, info.max_midi)}"
            )
        return 0

    track_index = choose_track(infos, args.track_index, args.track_name_contains)
    notes = parse_notes(mid, track_index=track_index, channel=args.channel)
    rows: list[dict[str, object]] = []
    for sequence_index, note in enumerate(notes):
        midi = note.midi + args.transpose
        start_s = note.start_s + args.time_offset_s
        end_s = note.end_s + args.time_offset_s
        if end_s - start_s < args.min_duration_s:
            continue
        rows.append(
            {
                "audio_path": args.audio_path,
                "midi": midi,
                "note": midi_to_note_name(midi),
                "start_s": f"{start_s:.6f}",
                "end_s": f"{end_s:.6f}",
                "sequence_index": sequence_index,
                "source_midi": str(args.midi),
                "track_index": note.track_index,
                "track_name": note.track_name,
                "channel": note.channel,
                "velocity": note.velocity,
                "source_midi_note": note.midi,
                "source_note": midi_to_note_name(note.midi),
                "start_tick": note.start_tick,
                "end_tick": note.end_tick,
            }
        )

    if not rows:
        raise ValueError("No MIDI notes survived filtering.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    iois = [notes[i + 1].start_s - notes[i].start_s for i in range(len(notes) - 1)]
    durations = [note.end_s - note.start_s for note in notes]
    info = infos[track_index]
    print(
        f"wrote {len(rows)} notes from track {track_index} {info.name!r} "
        f"to {args.out.resolve()}"
    )
    print(
        f"range={midi_to_note_name(min(int(row['midi']) for row in rows))}-"
        f"{midi_to_note_name(max(int(row['midi']) for row in rows))} "
        f"max_polyphony={max_polyphony(notes)}"
    )
    if iois:
        print(
            f"IOI seconds: min={min(iois):.3f} p10={percentile(iois, 10):.3f} "
            f"median={percentile(iois, 50):.3f} p90={percentile(iois, 90):.3f}"
        )
    print(
        f"duration seconds: min={min(durations):.3f} p10={percentile(durations, 10):.3f} "
        f"median={percentile(durations, 50):.3f} p90={percentile(durations, 90):.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
