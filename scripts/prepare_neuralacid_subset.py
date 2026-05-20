from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import urllib.request

HF_BASE = "https://huggingface.co/datasets/intrect/neuralacid-basslines/resolve/main"


def download(url: str, output: Path) -> bool:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 4096:
        return True
    if output.exists():
        output.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "bass-pitch-recog/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, output.open("wb") as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        return True
    except Exception as exc:
        print(f"Skipping {url}: {exc}")
        return False


def ensure_jsonl(output_dir: Path) -> Path:
    jsonl = output_dir / "train.jsonl"
    if not download(f"{HF_BASE}/train.jsonl", jsonl):
        raise RuntimeError("Could not download train.jsonl")
    return jsonl


def iter_rows(jsonl: Path, clips: int):
    with jsonl.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= clips:
                break
            yield json.loads(line)


def events_from_tokens(
    row: dict,
    *,
    min_duration_steps: int,
    tempo: float = 120.0,
) -> list[dict[str, object]]:
    sixteenth_s = (60.0 / tempo) / 4.0
    bar_s = sixteenth_s * 16
    tokens = row["tokens"]
    current_s = 0.0
    bar_index = -1
    events: list[dict[str, object]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "<BAR>":
            bar_index += 1
            current_s = max(current_s, bar_index * bar_s)
            i += 1
            continue
        if token.startswith("CHORD_") or token in {"<BOS>", "<EOS>"}:
            i += 1
            continue
        if token == "<REST>":
            duration_steps = 1
            if i + 1 < len(tokens) and tokens[i + 1].startswith("DUR_"):
                duration_steps = int(tokens[i + 1].split("_", 1)[1])
                i += 1
            current_s += duration_steps * sixteenth_s
            i += 1
            continue
        if token.startswith("NOTE_"):
            midi = int(token.split("_", 1)[1])
            duration_steps = 1
            if i + 1 < len(tokens) and tokens[i + 1].startswith("DUR_"):
                duration_steps = int(tokens[i + 1].split("_", 1)[1])
            start_s = current_s
            end_s = current_s + duration_steps * sixteenth_s
            if duration_steps >= min_duration_steps:
                events.append(
                    {
                        "midi": midi,
                        "start_s": start_s,
                        "end_s": end_s,
                        "duration_steps": duration_steps,
                        "roll_idx": row["roll_idx"],
                        "id": row["id"],
                    }
                )
            current_s = end_s
            i += 3 if i + 2 < len(tokens) and tokens[i + 2].startswith("VEL_") else 2
            continue
        i += 1
    return events


def write_manifest(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["audio_path", "midi", "start_s", "end_s", "roll_idx", "sample_id", "duration_steps"]
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a small NeuralAcid bassline subset for pitch benchmarks.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/neuralacid"), help="Output dataset directory.")
    parser.add_argument("--clips", type=int, default=40, help="Number of training clips to download.")
    parser.add_argument(
        "--min-duration-steps",
        type=int,
        default=3,
        help="Keep note events at least this many 16th notes long.",
    )
    parser.add_argument("--max-events", type=int, default=160, help="Maximum note events to keep in manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("data/neuralacid_manifest.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    jsonl = ensure_jsonl(args.out_dir)
    manifest_rows: list[dict[str, object]] = []
    audio_dir = args.out_dir / "train_audio"
    for row in iter_rows(jsonl, args.clips):
        sample_id = int(row["id"])
        filename = f"{sample_id:06d}.wav"
        if not download(f"{HF_BASE}/train_audio/{filename}", audio_dir / filename):
            continue
        for event in events_from_tokens(row, min_duration_steps=args.min_duration_steps):
            manifest_rows.append(
                {
                    "audio_path": str(Path("train_audio") / filename),
                    "midi": event["midi"],
                    "start_s": f"{float(event['start_s']):.6f}",
                    "end_s": f"{float(event['end_s']):.6f}",
                    "roll_idx": event["roll_idx"],
                    "sample_id": event["id"],
                    "duration_steps": event["duration_steps"],
                }
            )
            if len(manifest_rows) >= args.max_events:
                break
        if len(manifest_rows) >= args.max_events:
            break

    write_manifest(manifest_rows, args.manifest)
    print(f"Wrote {len(manifest_rows)} events to {args.manifest.resolve()}")
    print(f"Downloaded audio under {audio_dir.resolve()}")
    return 0 if manifest_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
