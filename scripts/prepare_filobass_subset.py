from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.midi import read_midi_notes
from bass_pitch.notes import midi_to_note_name

HF_BASE = "https://huggingface.co/datasets/xavriley/FiloBass/resolve/main"
HF_API = "https://huggingface.co/api/datasets/xavriley/FiloBass"


def download(url: str, output: Path) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 4096:
        return True
    if output.exists():
        output.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "bass-pitch-recog/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response, output.open("wb") as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        return True
    except Exception as exc:
        print(f"Skipping {url}: {exc}")
        return False


def list_filobass_tracks(midi_dir: str) -> list[str]:
    request = urllib.request.Request(HF_API, headers={"User-Agent": "bass-pitch-recog/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)

    audio_stems = {
        Path(item["rfilename"]).stem
        for item in data.get("siblings", [])
        if item.get("rfilename", "").startswith("audio_bass_stems/")
        and item.get("rfilename", "").lower().endswith(".mp3")
    }
    midi_stems = {
        Path(item["rfilename"]).stem
        for item in data.get("siblings", [])
        if item.get("rfilename", "").startswith(f"{midi_dir}/")
        and item.get("rfilename", "").lower().endswith(".mid")
    }
    return sorted(audio_stems & midi_stems)


def write_manifest(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "audio_path",
        "midi",
        "note",
        "start_s",
        "end_s",
        "track",
        "velocity",
        "channel",
        "midi_track",
    ]
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare FiloBass bass-stem/MIDI note manifest.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/filobass"), help="Output dataset directory.")
    parser.add_argument("--manifest", type=Path, default=Path("data/filobass_manifest.csv"))
    parser.add_argument("--tracks", type=int, default=3, help="Number of tracks to download and include.")
    parser.add_argument(
        "--midi-dir",
        default="midi_fully_aligned",
        choices=["midi_fully_aligned", "midi_downbeat_aligned", "midi_from_score"],
        help="FiloBass MIDI directory to use. fully_aligned is best for note-level audio evaluation.",
    )
    parser.add_argument(
        "--track-names",
        default="",
        help="Comma-separated track stems to use instead of the first --tracks available tracks.",
    )
    parser.add_argument("--min-duration-s", type=float, default=0.18, help="Drop very short notes.")
    parser.add_argument("--max-events", type=int, default=500, help="Maximum note events in the manifest.")
    parser.add_argument("--max-events-per-track", type=int, default=None, help="Maximum note events per selected track.")
    parser.add_argument(
        "--time-offset-s",
        type=float,
        default=0.0,
        help="Add this offset to MIDI note times when writing the audio segments.",
    )
    parser.add_argument(
        "--inner-trim-ratio",
        type=float,
        default=0.0,
        help="Trim this fraction from both sides of each note before writing the segment.",
    )
    parser.add_argument("--skip-download", action="store_true", help="Use already-downloaded files only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    available = list_filobass_tracks(args.midi_dir)
    if args.track_names.strip():
        selected = [name.strip() for name in args.track_names.split(",") if name.strip()]
    else:
        selected = available[: args.tracks]

    missing = [name for name in selected if name not in available]
    if missing:
        raise ValueError(f"Unknown FiloBass tracks: {missing}")

    rows: list[dict[str, object]] = []
    for stem in selected:
        audio_rel = Path("audio_bass_stems") / f"{stem}.mp3"
        midi_rel = Path(args.midi_dir) / f"{stem}.mid"
        audio_path = args.out_dir / audio_rel
        midi_path = args.out_dir / midi_rel
        if not args.skip_download:
            download(f"{HF_BASE}/{audio_rel.as_posix()}", audio_path)
            download(f"{HF_BASE}/{midi_rel.as_posix()}", midi_path)
        if not audio_path.exists() or not midi_path.exists():
            print(f"Skipping {stem}: audio or MIDI missing.")
            continue

        notes = read_midi_notes(midi_path)
        track_count = 0
        for note in notes:
            if note.duration_s < args.min_duration_s:
                continue
            trim_s = max(0.0, note.duration_s * args.inner_trim_ratio)
            start_s = note.start_s + args.time_offset_s + trim_s
            end_s = note.end_s + args.time_offset_s - trim_s
            if start_s < 0 or end_s <= start_s:
                continue
            rows.append(
                {
                    "audio_path": str(audio_rel),
                    "midi": note.midi,
                    "note": midi_to_note_name(note.midi),
                    "start_s": f"{start_s:.6f}",
                    "end_s": f"{end_s:.6f}",
                    "track": stem,
                    "velocity": note.velocity,
                    "channel": note.channel,
                    "midi_track": note.track,
                }
            )
            track_count += 1
            if args.max_events_per_track is not None and track_count >= args.max_events_per_track:
                break
            if len(rows) >= args.max_events:
                break
        if len(rows) >= args.max_events:
            break

    write_manifest(rows, args.manifest)
    print(f"Wrote {len(rows)} note events to {args.manifest.resolve()}")
    print(f"Tracks: {', '.join(selected)}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
