from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (SRC, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bass_pitch.benchmark import write_csv, write_json
from benchmark_line_in_degradations import materialize_profiles


STRATEGIES: dict[str, tuple[str, str, str]] = {
    "none": ("none", "none", "No preprocessing."),
    "dc_both": ("dc", "dc", "Remove DC for onset and verifier."),
    "hp20_both": ("dc+hp20", "dc+hp20", "Remove DC and sub-20 Hz rumble on both paths."),
    "hp30_both": ("dc+hp30", "dc+hp30", "Remove DC and sub-30 Hz rumble on both paths."),
    "onset_hp20_only": ("dc+hp20", "none", "Clean onset path only."),
    "verifier_hp20_only": ("none", "dc+hp20", "Clean verifier path only."),
    "auto_hum_verifier": ("none", "dc+auto_hum_notch", "Apply adaptive hum notch to verifier path."),
    "notch50_60_both": ("dc+notch50_60", "dc+notch50_60", "Always notch 50 and 60 Hz on both paths."),
    "rms_both": ("dc+rms_norm", "dc+rms_norm", "Normalize RMS on both paths."),
    "clip_guard_verifier": ("none", "dc+clip_guard", "Apply clipping guard to verifier path."),
    "production_light": ("dc+hp20", "dc+auto_hum_notch", "Light onset rumble cleanup plus adaptive verifier hum cleanup."),
}


def parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run_score_window(
    *,
    manifest: Path,
    out_dir: Path,
    onset_preprocess: str,
    verifier_preprocess: str,
    verifier_method: str,
    target_sr: int,
    limit: int | None,
) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "benchmark_score_window.py"),
        str(manifest),
        "--dataset-root",
        str(ROOT),
        "--algorithms",
        "energy_rise",
        "--verifier-methods",
        verifier_method,
        "--windows-s",
        "0.08",
        "--target-sr",
        str(target_sr),
        "--min-separation-s",
        "0.05",
        "--peak-pick-mode",
        "score_nms",
        "--candidate-assignment",
        "independent",
        "--time-prior-weight",
        "1.0",
        "--pitch-duration-s",
        "0.18",
        "--verifier-frame-length",
        "4096",
        "--verifier-hop-length",
        "1024",
        "--onset-preprocess",
        onset_preprocess,
        "--verifier-preprocess",
        verifier_preprocess,
        "--out-dir",
        str(out_dir),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    subprocess.run(command, cwd=str(ROOT), check=True)


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return float(text)


def load_primary_summary(path: Path, verifier_method: str) -> dict[str, object]:
    rows = read_csv_rows(path)
    candidates = [
        row
        for row in rows
        if row.get("split") == "all"
        and row.get("verifier_method") == verifier_method
        and abs((_float_or_none(row.get("window_s")) or -1.0) - 0.08) < 1e-9
    ]
    if not candidates:
        raise ValueError(f"No all-split {verifier_method} 80ms summary found in {path}.")
    return candidates[0]


def write_heatmap(rows: list[dict[str, object]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    profiles = list(dict.fromkeys(str(row["profile"]) for row in rows))
    strategies = list(dict.fromkeys(str(row["strategy"]) for row in rows))
    values = np.full((len(strategies), len(profiles)), np.nan, dtype=np.float64)
    for row in rows:
        i = strategies.index(str(row["strategy"]))
        j = profiles.index(str(row["profile"]))
        value = _float_or_none(row.get("combined_hit_80ms"))
        if value is not None:
            values[i, j] = 100.0 * value

    fig, ax = plt.subplots(figsize=(1.25 * len(profiles) + 3.5, 0.42 * len(strategies) + 2.5))
    image = ax.imshow(values, vmin=90.0, vmax=100.0, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(profiles)), labels=profiles, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(strategies)), labels=strategies)
    ax.set_title("Score-window combined@80ms by preprocessing")
    for i in range(len(strategies)):
        for j in range(len(profiles)):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="%")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark lightweight preprocessing chains for line-in recognition.")
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=ROOT / "data" / "recog_test_1_manifest_offset_m0p025_corrected.csv",
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--profiles", default="clean,lowpass_1k,lowpass_500,hum_50hz,hum_60hz,noise_10db,hard_clip")
    parser.add_argument(
        "--strategies",
        default="none,dc_both,hp20_both,onset_hp20_only,verifier_hp20_only,auto_hum_verifier,notch50_60_both,production_light",
    )
    parser.add_argument("--verifier-method", default="tone_robust")
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--audio-out-dir", type=Path, default=ROOT / "data" / "line_in_degraded")
    parser.add_argument("--manifest-out-dir", type=Path, default=ROOT / "data" / "line_in_degraded_manifests")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "line_in_preprocess_benchmark_v1")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    profiles = parse_csv_strings(args.profiles)
    strategy_names = parse_csv_strings(args.strategies)
    unknown = sorted(set(strategy_names) - set(STRATEGIES))
    if unknown:
        raise ValueError(f"Unknown preprocessing strategies: {', '.join(unknown)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    profile_rows = materialize_profiles(
        source_manifest=args.manifest,
        dataset_root=args.dataset_root,
        profiles=profiles,
        audio_out_dir=args.audio_out_dir,
        manifest_out_dir=args.manifest_out_dir,
        seed=20260520,
    )

    summary_rows: list[dict[str, object]] = []
    for profile_row in profile_rows:
        profile = str(profile_row["profile"])
        manifest = Path(str(profile_row["manifest"]))
        for strategy in strategy_names:
            onset_preprocess, verifier_preprocess, description = STRATEGIES[strategy]
            run_dir = args.out_dir / "runs" / profile / strategy
            run_score_window(
                manifest=manifest,
                out_dir=run_dir,
                onset_preprocess=onset_preprocess,
                verifier_preprocess=verifier_preprocess,
                verifier_method=args.verifier_method,
                target_sr=args.target_sr,
                limit=args.limit,
            )
            summary = load_primary_summary(run_dir / "score_window_summary.csv", args.verifier_method)
            summary_rows.append(
                {
                    "profile": profile,
                    "strategy": strategy,
                    "strategy_description": description,
                    "onset_preprocess": onset_preprocess,
                    "verifier_preprocess": verifier_preprocess,
                    "verifier_method": args.verifier_method,
                    "combined_hit_50ms": summary.get("combined_hit_50ms", ""),
                    "combined_hit_80ms": summary.get("combined_hit_80ms", ""),
                    "timing_hit_50ms": summary.get("timing_hit_50ms", ""),
                    "timing_hit_80ms": summary.get("timing_hit_80ms", ""),
                    "pitch_recall": summary.get("pitch_recall", ""),
                    "pitch_false_accept_rate": summary.get("pitch_false_accept_rate", ""),
                    "median_abs_timing_error_ms": summary.get("median_abs_timing_error_ms", ""),
                    "real_time_factor": summary.get("real_time_factor", ""),
                }
            )

    write_csv(args.out_dir / "preprocess_summary.csv", summary_rows)
    write_json(args.out_dir / "preprocess_summary.json", summary_rows)
    write_heatmap(summary_rows, args.out_dir / "preprocess_combined80_heatmap.png")

    print(f"Wrote preprocessing benchmark to {args.out_dir.resolve()}")
    print("profile,strategy,combined80,FAR")
    for row in summary_rows:
        combined = _float_or_none(row.get("combined_hit_80ms"))
        far = _float_or_none(row.get("pitch_false_accept_rate"))
        combined_text = "" if combined is None else f"{100.0 * combined:.2f}"
        far_text = "" if far is None else f"{100.0 * far:.2f}"
        print(f"{row['profile']},{row['strategy']},{combined_text},{far_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
