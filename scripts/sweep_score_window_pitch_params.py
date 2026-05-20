from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def read_best_summary(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [row for row in csv.DictReader(fh) if row["split"] == "test"]
    out: list[dict[str, object]] = []
    for row in rows:
        out.append(
            {
                "onset_algorithm": row["onset_algorithm"],
                "verifier_method": row["verifier_method"],
                "window_s": float(row["window_s"]),
                "candidate_coverage": float(row["candidate_coverage"]),
                "timing_hit_50ms": float(row["timing_hit_50ms"]),
                "timing_hit_80ms": float(row["timing_hit_80ms"]),
                "pitch_recall": float(row["pitch_recall"]),
                "pitch_false_accept_rate": float(row["pitch_false_accept_rate"]),
                "combined_hit_50ms": float(row["combined_hit_50ms"]),
                "combined_hit_80ms": float(row["combined_hit_80ms"]),
                "median_abs_timing_error_ms": row["median_abs_timing_error_ms"],
                "real_time_factor": row["real_time_factor"],
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep score-window pitch slice parameters.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw/IDMT-SMT-BASS-SINGLE-TRACKS")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=ROOT / ".conda/bass-pitch-ml/python.exe")
    parser.add_argument("--delays-s", default="0,0.02,0.035,0.05,0.08")
    parser.add_argument("--durations-s", default="0.12,0.18,0.25,0.35")
    parser.add_argument("--center-ratios", default="1.0,0.75,0.55")
    parser.add_argument("--windows-s", default="0.08")
    parser.add_argument("--time-prior-weight", type=float, default=1.0)
    parser.add_argument("--algorithms", default="energy_rise")
    parser.add_argument("--verifier-methods", default="hps_margin")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: list[dict[str, object]] = []
    script = ROOT / "scripts/benchmark_score_window.py"
    delays = parse_csv_floats(args.delays_s)
    durations = parse_csv_floats(args.durations_s)
    ratios = parse_csv_floats(args.center_ratios)

    for delay in delays:
        for duration in durations:
            for ratio in ratios:
                run_name = f"delay{int(round(delay*1000)):03d}_dur{int(round(duration*1000)):03d}_ratio{int(round(ratio*100)):03d}"
                run_dir = args.out_dir / "runs" / run_name
                command = [
                    str(args.python),
                    str(script),
                    str(args.manifest),
                    "--dataset-root",
                    str(args.dataset_root),
                    "--algorithms",
                    args.algorithms,
                    "--verifier-methods",
                    args.verifier_methods,
                    "--windows-s",
                    args.windows_s,
                    "--time-prior-weight",
                    str(args.time_prior_weight),
                    "--pitch-delay-s",
                    str(delay),
                    "--pitch-duration-s",
                    str(duration),
                    "--pitch-center-ratio",
                    str(ratio),
                    "--out-dir",
                    str(run_dir),
                ]
                if args.limit is not None:
                    command.extend(["--limit", str(args.limit)])
                print("RUN", run_name, flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
                for summary in read_best_summary(run_dir / "score_window_summary.csv"):
                    rows.append(
                        {
                            "delay_s": delay,
                            "duration_s": duration,
                            "center_ratio": ratio,
                            "run_dir": str(run_dir),
                            **summary,
                        }
                    )

    write_csv(args.out_dir / "pitch_param_sweep_summary.csv", rows)
    best50 = sorted(rows, key=lambda row: float(row["combined_hit_50ms"]), reverse=True)[:10]
    best80 = sorted(rows, key=lambda row: float(row["combined_hit_80ms"]), reverse=True)[:10]
    print("\nBest combined@50")
    for row in best50:
        print(
            f"delay={row['delay_s']:.3f} dur={row['duration_s']:.3f} ratio={row['center_ratio']:.2f} "
            f"pitch={100*float(row['pitch_recall']):.2f}% FAR={100*float(row['pitch_false_accept_rate']):.2f}% "
            f"c50={100*float(row['combined_hit_50ms']):.2f}% c80={100*float(row['combined_hit_80ms']):.2f}%"
        )
    print("\nBest combined@80")
    for row in best80:
        print(
            f"delay={row['delay_s']:.3f} dur={row['duration_s']:.3f} ratio={row['center_ratio']:.2f} "
            f"pitch={100*float(row['pitch_recall']):.2f}% FAR={100*float(row['pitch_false_accept_rate']):.2f}% "
            f"c50={100*float(row['combined_hit_50ms']):.2f}% c80={100*float(row['combined_hit_80ms']):.2f}%"
        )
    print(f"\nWrote sweep summary to {(args.out_dir / 'pitch_param_sweep_summary.csv').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
