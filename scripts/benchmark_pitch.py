from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.algorithms import ALGORITHMS, CORE_ALGORITHMS
from bass_pitch.benchmark import format_summary_table, load_manifest, run_benchmark, write_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark bass pitch-class recognition accuracy and speed from an annotated CSV manifest."
    )
    parser.add_argument("manifest", type=Path, help="CSV with audio_path plus midi/note/frequency_hz/pitch_class.")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Base directory for relative audio_path values.")
    parser.add_argument(
        "--algorithms",
        default=",".join(CORE_ALGORITHMS.keys()),
        help=f"Comma-separated algorithms. Available: {', '.join(ALGORITHMS)}",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of manifest rows for quick tests.")
    parser.add_argument("--fmin", type=float, default=35.0, help="Minimum F0 in Hz. E1 is 41.2 Hz.")
    parser.add_argument("--fmax", type=float, default=250.0, help="Maximum F0 in Hz. G3 is 196 Hz.")
    parser.add_argument("--frame-length", type=int, default=None, help="Override detector frame length.")
    parser.add_argument("--hop-length", type=int, default=1024, help="Hop size in samples.")
    parser.add_argument("--trim-edges-ms", type=float, default=40.0, help="Trim attack/release edges in each segment.")
    parser.add_argument(
        "--loop-stable-min-duration-s",
        type=float,
        default=0.0,
        help="If >0, loop the middle/stable part of shorter clips until this duration.",
    )
    parser.add_argument(
        "--loop-stable-ratio",
        type=float,
        default=0.55,
        help="Fraction of the clip center to use as the stable loop source.",
    )
    parser.add_argument(
        "--loop-stable-crossfade-ms",
        type=float,
        default=6.0,
        help="Crossfade length used when looping the stable region.",
    )
    parser.add_argument("--target-sr", type=int, default=None, help="Optional resampling rate before detection.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Directory for CSV/JSON outputs.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = [name.strip() for name in args.algorithms.split(",") if name.strip()]
    items = load_manifest(args.manifest, dataset_root=args.dataset_root)
    results, summary = run_benchmark(
        items,
        algorithms,
        limit=args.limit,
        fmin=args.fmin,
        fmax=args.fmax,
        frame_length=args.frame_length,
        hop_length=args.hop_length,
        trim_edges_ms=args.trim_edges_ms,
        loop_stable_min_duration_s=args.loop_stable_min_duration_s,
        loop_stable_ratio=args.loop_stable_ratio,
        loop_stable_crossfade_ms=args.loop_stable_crossfade_ms,
        target_sr=args.target_sr,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "pitch_benchmark_detail.csv", results)
    write_csv(args.out_dir / "pitch_benchmark_summary.csv", summary)
    write_json(args.out_dir / "pitch_benchmark_summary.json", summary)

    print(format_summary_table(summary))
    print(f"\nWrote detail and summary files to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
