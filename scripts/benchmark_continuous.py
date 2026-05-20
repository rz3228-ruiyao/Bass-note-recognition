from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.algorithms import ALGORITHMS
from bass_pitch.benchmark import load_manifest, write_json
from bass_pitch.continuous import (
    format_continuous_summary,
    run_continuous_benchmark,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark continuous bass-note tracking without using annotated note boundaries."
    )
    parser.add_argument("manifest", type=Path, help="CSV with audio_path, midi, start_s and end_s columns.")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Base directory for relative audio paths.")
    parser.add_argument(
        "--algorithms",
        default="hps,bass_adf,swipe_prime,twm",
        help=f"Comma-separated algorithms. Available: {', '.join(ALGORITHMS)}",
    )
    parser.add_argument("--fmin", type=float, default=35.0)
    parser.add_argument("--fmax", type=float, default=900.0)
    parser.add_argument("--frame-length", type=int, default=1536)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--degradation", choices=["none", "phone_amp"], default="none")
    parser.add_argument("--energy-threshold", type=float, default=0.025)
    parser.add_argument("--smooth-frames", type=int, default=3)
    parser.add_argument("--max-gap-s", type=float, default=0.045)
    parser.add_argument("--min-note-duration-s", type=float, default=0.06)
    parser.add_argument("--onset-tolerance-s", type=float, default=0.12)
    parser.add_argument("--min-overlap-s", type=float, default=0.03)
    parser.add_argument("--out-dir", type=Path, default=Path("results/continuous"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = [name.strip() for name in args.algorithms.split(",") if name.strip()]
    items = load_manifest(args.manifest, dataset_root=args.dataset_root)
    predictions, matches, summary = run_continuous_benchmark(
        items,
        algorithms,
        fmin=args.fmin,
        fmax=args.fmax,
        frame_length=args.frame_length,
        hop_length=args.hop_length,
        target_sr=args.target_sr,
        degradation=args.degradation,
        energy_threshold=args.energy_threshold,
        smooth_frames=args.smooth_frames,
        max_gap_s=args.max_gap_s,
        min_note_duration_s=args.min_note_duration_s,
        onset_tolerance_s=args.onset_tolerance_s,
        min_overlap_s=args.min_overlap_s,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "continuous_predictions.csv", predictions)
    write_csv(args.out_dir / "continuous_matches.csv", matches)
    write_csv(args.out_dir / "continuous_summary.csv", summary)
    write_json(args.out_dir / "continuous_summary.json", summary)

    print(format_continuous_summary(summary))
    print(f"\nWrote continuous benchmark files to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
