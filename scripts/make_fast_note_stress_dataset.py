from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import read_audio, slice_audio
from bass_pitch.benchmark import ManifestItem, load_manifest
from bass_pitch.notes import midi_to_note_name


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def source_duration(item: ManifestItem) -> float:
    if item.start_s is None or item.end_s is None:
        return 0.0
    return max(0.0, float(item.end_s) - float(item.start_s))


def fade_out(y: np.ndarray, sr: int, fade_ms: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).copy()
    fade = int(round(fade_ms * 0.001 * sr))
    fade = max(0, min(fade, len(y)))
    if fade > 1:
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return y


def normalize_peak(y: np.ndarray, target_peak: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak <= 1e-8:
        return y
    return np.asarray(y * (target_peak / peak), dtype=np.float32)


def write_wav(path: Path, sr: int, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    wavfile.write(str(path), sr, np.asarray(np.clip(y, -1.0, 1.0) * 32767.0, dtype=np.int16))


def build_source_pool(
    manifest: Path,
    *,
    dataset_root: Path | None,
    min_source_duration_s: float,
) -> list[ManifestItem]:
    items = [
        item
        for item in load_manifest(manifest, dataset_root=dataset_root)
        if item.start_s is not None
        and item.end_s is not None
        and item.target_midi is not None
        and source_duration(item) >= min_source_duration_s
    ]
    if not items:
        raise ValueError("No source notes survived filtering.")
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fast-note stress audio from real annotated bass notes.")
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw/IDMT-SMT-BASS-SINGLE-TRACKS")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/fast_note_stress")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--iois-s", default="0.075,0.10,0.125,0.15,0.20")
    parser.add_argument("--tracks-per-ioi", type=int, default=10)
    parser.add_argument("--notes-per-track", type=int, default=32)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--count-in-s", type=float, default=0.25)
    parser.add_argument("--note-duty", type=float, default=0.90)
    parser.add_argument("--fade-out-ms", type=float, default=4.0)
    parser.add_argument("--target-peak", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=20260520)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    iois = parse_csv_floats(args.iois_s)
    min_source_duration = max(iois) * min(max(args.note_duty, 0.1), 1.0)
    source_items = build_source_pool(
        args.source_manifest,
        dataset_root=args.dataset_root,
        min_source_duration_s=min_source_duration,
    )
    rng = random.Random(args.seed)
    audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    manifest_path = args.manifest or (args.out_dir / "manifest.csv")

    track_id = 1
    for ioi_s in iois:
        note_duration_s = max(0.02, ioi_s * args.note_duty)
        expression_style = f"FAST{int(round(ioi_s * 1000)):03d}"
        for local_track in range(1, args.tracks_per_ioi + 1):
            selected_items = [rng.choice(source_items) for _ in range(args.notes_per_track)]
            audio_duration_s = args.count_in_s + args.notes_per_track * ioi_s + note_duration_s + 0.1
            y_out = np.zeros(int(round(audio_duration_s * args.target_sr)), dtype=np.float32)
            audio_rel = Path("audio") / f"fast_{int(round(ioi_s * 1000)):03d}_{local_track:03d}.wav"
            audio_path = args.out_dir / audio_rel

            for note_index, item in enumerate(selected_items):
                sr, y = audio_cache.get(item.audio_path, (None, None))  # type: ignore[assignment]
                if sr is None or y is None:
                    sr, y = read_audio(item.audio_path, target_sr=args.target_sr)
                    audio_cache[item.audio_path] = (sr, y)
                start_s = args.count_in_s + note_index * ioi_s
                end_s = start_s + note_duration_s
                clip = slice_audio(y, sr, float(item.start_s), float(item.start_s) + note_duration_s)
                clip = fade_out(clip, sr, args.fade_out_ms)
                clip = normalize_peak(clip, args.target_peak)
                start = int(round(start_s * args.target_sr))
                stop = min(len(y_out), start + len(clip))
                y_out[start:stop] += clip[: stop - start]

                midi = int(item.target_midi)
                rows.append(
                    {
                        "audio_path": str(audio_rel),
                        "midi": midi,
                        "note": midi_to_note_name(midi),
                        "start_s": f"{start_s:.6f}",
                        "end_s": f"{end_s:.6f}",
                        "track": f"{track_id:03d}",
                        "sequence_index": note_index,
                        "ioi_s": f"{ioi_s:.6f}",
                        "expression_style": expression_style,
                        "source_audio_path": str(item.audio_path),
                        "source_start_s": f"{float(item.start_s):.6f}",
                        "source_end_s": f"{float(item.end_s):.6f}",
                        "source_duration_s": f"{source_duration(item):.6f}",
                    }
                )

            write_wav(audio_path, args.target_sr, y_out)
            track_id += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"source_notes={len(source_items)} generated_notes={len(rows)}")
    print(f"wrote manifest to {manifest_path.resolve()}")
    print(f"wrote audio under {(args.out_dir / 'audio').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
