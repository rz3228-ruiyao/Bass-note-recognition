"""Small Standard MIDI File parser for note timing manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct


@dataclass(frozen=True)
class MidiNote:
    midi: int
    velocity: int
    channel: int
    track: int
    start_tick: int
    end_tick: int
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class _MidiEvent:
    tick: int
    order: int
    track: int
    kind: str
    channel: int
    note: int
    velocity: int


def _read_varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def _read_chunk(data: bytes, pos: int) -> tuple[bytes, bytes, int]:
    chunk_type = data[pos : pos + 4]
    length = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
    start = pos + 8
    end = start + length
    return chunk_type, data[start:end], end


def _parse_track(track_data: bytes, track_index: int, order_start: int) -> tuple[list[_MidiEvent], list[tuple[int, int]], int]:
    pos = 0
    tick = 0
    running_status: int | None = None
    events: list[_MidiEvent] = []
    tempos: list[tuple[int, int]] = []
    order = order_start

    while pos < len(track_data):
        delta, pos = _read_varlen(track_data, pos)
        tick += delta
        first = track_data[pos]
        if first & 0x80:
            status = first
            pos += 1
            if status < 0xF0:
                running_status = status
        elif running_status is not None:
            status = running_status
        else:
            raise ValueError(f"MIDI running status used before status byte in track {track_index}.")

        if status == 0xFF:
            meta_type = track_data[pos]
            pos += 1
            length, pos = _read_varlen(track_data, pos)
            payload = track_data[pos : pos + length]
            pos += length
            if meta_type == 0x51 and length == 3:
                tempos.append((tick, int.from_bytes(payload, "big")))
            elif meta_type == 0x2F:
                break
            continue

        if status in (0xF0, 0xF7):
            length, pos = _read_varlen(track_data, pos)
            pos += length
            continue

        event_type = status & 0xF0
        channel = status & 0x0F
        data_lengths = {
            0x80: 2,
            0x90: 2,
            0xA0: 2,
            0xB0: 2,
            0xC0: 1,
            0xD0: 1,
            0xE0: 2,
        }
        length = data_lengths.get(event_type)
        if length is None:
            raise ValueError(f"Unsupported MIDI status byte 0x{status:02x} in track {track_index}.")

        payload = track_data[pos : pos + length]
        pos += length

        if event_type in (0x80, 0x90):
            note = payload[0]
            velocity = payload[1]
            kind = "note_on" if event_type == 0x90 and velocity > 0 else "note_off"
            events.append(
                _MidiEvent(
                    tick=tick,
                    order=order,
                    track=track_index,
                    kind=kind,
                    channel=channel,
                    note=note,
                    velocity=velocity,
                )
            )
            order += 1

    return events, tempos, order


def _tempo_map_to_seconds_fn(tempos: list[tuple[int, int]], ticks_per_quarter: int):
    merged = [(0, 500000)]
    for tick, tempo in sorted(tempos):
        if tick == 0:
            merged[0] = (0, tempo)
        elif tick > merged[-1][0]:
            merged.append((tick, tempo))
        else:
            merged[-1] = (tick, tempo)

    def tick_to_seconds(target_tick: int) -> float:
        seconds = 0.0
        last_tick = 0
        current_tempo = merged[0][1]
        for tick, tempo in merged[1:]:
            if target_tick <= tick:
                break
            seconds += (tick - last_tick) * current_tempo / 1_000_000.0 / ticks_per_quarter
            last_tick = tick
            current_tempo = tempo
        seconds += (target_tick - last_tick) * current_tempo / 1_000_000.0 / ticks_per_quarter
        return seconds

    return tick_to_seconds


def read_midi_notes(path: str | Path) -> list[MidiNote]:
    data = Path(path).read_bytes()
    chunk_type, header, pos = _read_chunk(data, 0)
    if chunk_type != b"MThd":
        raise ValueError(f"{path} is not a Standard MIDI File.")
    _, n_tracks, division = struct.unpack(">HHH", header[:6])
    if division & 0x8000:
        raise ValueError("SMPTE-time MIDI files are not supported.")
    ticks_per_quarter = int(division)

    all_events: list[_MidiEvent] = []
    tempos: list[tuple[int, int]] = []
    order = 0
    for track_index in range(n_tracks):
        chunk_type, track_data, pos = _read_chunk(data, pos)
        if chunk_type != b"MTrk":
            raise ValueError(f"Expected MTrk chunk in {path}, got {chunk_type!r}.")
        events, track_tempos, order = _parse_track(track_data, track_index, order)
        all_events.extend(events)
        tempos.extend(track_tempos)

    tick_to_seconds = _tempo_map_to_seconds_fn(tempos, ticks_per_quarter)
    active: dict[tuple[int, int, int], list[_MidiEvent]] = {}
    notes: list[MidiNote] = []
    for event in sorted(all_events, key=lambda e: (e.tick, 0 if e.kind == "note_off" else 1, e.order)):
        key = (event.track, event.channel, event.note)
        if event.kind == "note_on":
            active.setdefault(key, []).append(event)
            continue
        starts = active.get(key)
        if not starts:
            continue
        start = starts.pop(0)
        if event.tick <= start.tick:
            continue
        notes.append(
            MidiNote(
                midi=event.note,
                velocity=start.velocity,
                channel=event.channel,
                track=event.track,
                start_tick=start.tick,
                end_tick=event.tick,
                start_s=tick_to_seconds(start.tick),
                end_s=tick_to_seconds(event.tick),
            )
        )

    return sorted(notes, key=lambda note: (note.start_s, note.end_s, note.midi))
