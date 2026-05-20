from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import read_audio
from bass_pitch.benchmark import load_manifest, run_benchmark, write_csv, write_json
from bass_pitch.degrade import (
    LINE_IN_DEGRADATION_DESCRIPTIONS,
    apply_line_in_degradation,
    line_in_degradation_profiles,
)


DEFAULT_PROFILES = ",".join(
    [
        "clean",
        "sr_16k",
        "sr_8k",
        "lowpass_1k",
        "lowpass_500",
        "highpass_80",
        "highpass_120",
        "bandpass_100_1500",
        "hum_50hz",
        "hum_60hz",
        "noise_30db",
        "noise_20db",
        "noise_10db",
        "soft_clip",
        "hard_clip",
        "bitcrush_12bit",
        "bitcrush_8bit",
    ]
)


def parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def write_wav(path: Path, sr: int, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)
    wavfile.write(str(path), int(sr), np.asarray(np.clip(x, -1.0, 1.0) * 32767.0, dtype=np.int16))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_manifest_copy(source_manifest: Path, audio_path: Path, out_path: Path) -> None:
    rows = read_csv_rows(source_manifest)
    if not rows:
        raise ValueError(f"Manifest has no rows: {source_manifest}")
    for row in rows:
        row["audio_path"] = str(audio_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def source_audio_path(manifest: Path, dataset_root: Path | None) -> Path:
    items = load_manifest(manifest, dataset_root=dataset_root)
    paths = sorted({item.audio_path for item in items})
    if len(paths) != 1:
        raise ValueError("This benchmark script currently expects one source audio file in the manifest.")
    return paths[0]


def materialize_profiles(
    *,
    source_manifest: Path,
    dataset_root: Path | None,
    profiles: list[str],
    audio_out_dir: Path,
    manifest_out_dir: Path,
    seed: int,
) -> list[dict[str, object]]:
    audio_path = source_audio_path(source_manifest, dataset_root)
    sr, y = read_audio(audio_path)
    rows: list[dict[str, object]] = []

    for profile in profiles:
        out_sr, degraded = apply_line_in_degradation(y, sr, profile, seed=seed)
        degraded_audio = audio_out_dir / f"{audio_path.stem}_{profile}.wav"
        degraded_manifest = manifest_out_dir / f"{source_manifest.stem}_{profile}.csv"
        write_wav(degraded_audio, out_sr, degraded)
        write_manifest_copy(source_manifest, degraded_audio.resolve(), degraded_manifest)
        rows.append(
            {
                "profile": profile,
                "description": LINE_IN_DEGRADATION_DESCRIPTIONS.get(profile, ""),
                "source_audio_path": str(audio_path),
                "audio_path": str(degraded_audio.resolve()),
                "manifest": str(degraded_manifest.resolve()),
                "sample_rate": out_sr,
                "duration_s": len(degraded) / out_sr if out_sr else 0.0,
                "rms": float(np.sqrt(np.mean(np.square(degraded)))) if len(degraded) else 0.0,
                "peak": float(np.max(np.abs(degraded))) if len(degraded) else 0.0,
            }
        )
    return rows


def run_pitch_benchmarks(
    *,
    profiles: list[dict[str, object]],
    algorithms: list[str],
    limit: int | None,
    out_dir: Path,
    target_sr: int | None,
    trim_edges_ms: float,
    fmax: float,
) -> list[dict[str, object]]:
    all_summary: list[dict[str, object]] = []
    for profile_row in profiles:
        profile = str(profile_row["profile"])
        manifest = Path(str(profile_row["manifest"]))
        items = load_manifest(manifest)
        detail, summary = run_benchmark(
            items,
            algorithms,
            limit=limit,
            fmin=35.0,
            fmax=fmax,
            frame_length=None,
            hop_length=1024,
            trim_edges_ms=trim_edges_ms,
            target_sr=target_sr,
        )
        profile_dir = out_dir / "pitch" / profile
        profile_dir.mkdir(parents=True, exist_ok=True)
        for row in detail:
            row["profile"] = profile
        for row in summary:
            row["profile"] = profile
            row["description"] = profile_row.get("description", "")
            all_summary.append(row)
        write_csv(profile_dir / "pitch_benchmark_detail.csv", detail)
        write_csv(profile_dir / "pitch_benchmark_summary.csv", summary)
        write_json(profile_dir / "pitch_benchmark_summary.json", summary)
    return all_summary


def load_existing_summary(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [dict(row) for row in read_csv_rows(path)]


def run_score_window_profile(
    *,
    manifest: Path,
    out_dir: Path,
    algorithms: str,
    verifier_methods: str,
    windows_s: str,
    target_sr: int,
    limit: int | None,
    pitch_duration_s: float,
) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "benchmark_score_window.py"),
        str(manifest),
        "--dataset-root",
        str(ROOT),
        "--algorithms",
        algorithms,
        "--verifier-methods",
        verifier_methods,
        "--windows-s",
        windows_s,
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
        str(pitch_duration_s),
        "--verifier-frame-length",
        "4096",
        "--verifier-hop-length",
        "1024",
        "--out-dir",
        str(out_dir),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    subprocess.run(command, cwd=str(ROOT), check=True)


def run_score_window_benchmarks(
    *,
    profiles: list[dict[str, object]],
    out_dir: Path,
    algorithms: str,
    verifier_methods: str,
    windows_s: str,
    target_sr: int,
    limit: int | None,
    pitch_duration_s: float,
) -> list[dict[str, object]]:
    all_summary: list[dict[str, object]] = []
    for profile_row in profiles:
        profile = str(profile_row["profile"])
        manifest = Path(str(profile_row["manifest"]))
        profile_dir = out_dir / "score_window" / profile
        run_score_window_profile(
            manifest=manifest,
            out_dir=profile_dir,
            algorithms=algorithms,
            verifier_methods=verifier_methods,
            windows_s=windows_s,
            target_sr=target_sr,
            limit=limit,
            pitch_duration_s=pitch_duration_s,
        )
        for row in read_csv_rows(profile_dir / "score_window_summary.csv"):
            row["profile"] = profile
            row["description"] = str(profile_row.get("description", ""))
            all_summary.append(row)
    return all_summary


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return float(text)


def aggregate_best_rows(
    *,
    profile_rows: list[dict[str, object]],
    pitch_summary: list[dict[str, object]],
    score_summary: list[dict[str, object]],
    primary_window_s: float,
    primary_verifier: str,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    pitch_by_profile: dict[str, list[dict[str, object]]] = {}
    for row in pitch_summary:
        pitch_by_profile.setdefault(str(row["profile"]), []).append(row)
    score_by_profile: dict[str, list[dict[str, object]]] = {}
    for row in score_summary:
        score_by_profile.setdefault(str(row["profile"]), []).append(row)

    for profile_row in profile_rows:
        profile = str(profile_row["profile"])
        pitch_rows = pitch_by_profile.get(profile, [])
        best_pitch = max(pitch_rows, key=lambda row: _float_or_none(row.get("exact_midi_accuracy")) or -1.0, default={})
        score_candidates = [
            row
            for row in score_by_profile.get(profile, [])
            if str(row.get("split")) == "all"
            and str(row.get("verifier_method")) == primary_verifier
            and abs((_float_or_none(row.get("window_s")) or -999.0) - primary_window_s) < 1e-9
        ]
        score_row = score_candidates[0] if score_candidates else {}
        out.append(
            {
                "profile": profile,
                "description": profile_row.get("description", ""),
                "sample_rate": profile_row.get("sample_rate", ""),
                "best_pitch_algorithm": best_pitch.get("algorithm", ""),
                "best_exact_midi_accuracy": best_pitch.get("exact_midi_accuracy", ""),
                "hps_exact_midi_accuracy": next(
                    (row.get("exact_midi_accuracy", "") for row in pitch_rows if row.get("algorithm") == "hps"),
                    "",
                ),
                "yin_exact_midi_accuracy": next(
                    (row.get("exact_midi_accuracy", "") for row in pitch_rows if row.get("algorithm") == "yin"),
                    "",
                ),
                "autocorrelation_exact_midi_accuracy": next(
                    (
                        row.get("exact_midi_accuracy", "")
                        for row in pitch_rows
                        if row.get("algorithm") == "autocorrelation"
                    ),
                    "",
                ),
                "score_window_combined_hit_50ms": score_row.get("combined_hit_50ms", ""),
                "score_window_combined_hit_80ms": score_row.get("combined_hit_80ms", ""),
                "score_window_timing_hit_50ms": score_row.get("timing_hit_50ms", ""),
                "score_window_timing_hit_80ms": score_row.get("timing_hit_80ms", ""),
                "score_window_pitch_recall": score_row.get("pitch_recall", ""),
                "score_window_false_accept_rate": score_row.get("pitch_false_accept_rate", ""),
                "score_window_median_abs_timing_error_ms": score_row.get("median_abs_timing_error_ms", ""),
            }
        )
    return out


def write_plot(best_rows: list[dict[str, object]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    profiles = [str(row["profile"]) for row in best_rows]
    best_pitch = [100.0 * (_float_or_none(row.get("best_exact_midi_accuracy")) or 0.0) for row in best_rows]
    score_hit = [100.0 * (_float_or_none(row.get("score_window_combined_hit_80ms")) or 0.0) for row in best_rows]
    y = np.arange(len(profiles))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(5.5, 0.36 * len(profiles))), sharey=True)
    axes[0].barh(y, best_pitch, color="#3f7f93")
    axes[0].set_title("Given-boundary best exact MIDI")
    axes[0].set_xlabel("accuracy (%)")
    axes[0].set_xlim(0, 101)
    axes[0].set_yticks(y, labels=profiles)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, score_hit, color="#b0604d")
    axes[1].set_title("Score-window combined@80ms")
    axes[1].set_xlabel("hit rate (%)")
    axes[1].set_xlim(0, 101)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark line-in degradation stress tests on one aligned recording.")
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=ROOT / "data" / "recog_test_1_manifest_offset_m0p025_corrected.csv",
    )
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--profiles", default=DEFAULT_PROFILES)
    parser.add_argument("--pitch-algorithms", default="hps,yin,autocorrelation")
    parser.add_argument("--skip-pitch", action="store_true")
    parser.add_argument("--skip-score-window", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--pitch-target-sr", type=int, default=None)
    parser.add_argument("--pitch-trim-edges-ms", type=float, default=0.0)
    parser.add_argument("--pitch-fmax", type=float, default=500.0)
    parser.add_argument("--score-target-sr", type=int, default=22050)
    parser.add_argument("--score-algorithms", default="energy_rise")
    parser.add_argument("--score-verifier-methods", default="combined_margin,f0_autocorrelation,tone_robust")
    parser.add_argument("--score-windows-s", default="0.08")
    parser.add_argument("--score-primary-window-s", type=float, default=0.08)
    parser.add_argument("--score-primary-verifier", default="tone_robust")
    parser.add_argument("--score-pitch-duration-s", type=float, default=0.18)
    parser.add_argument("--audio-out-dir", type=Path, default=ROOT / "data" / "line_in_degraded")
    parser.add_argument("--manifest-out-dir", type=Path, default=ROOT / "data" / "line_in_degraded_manifests")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "line_in_degradation_benchmark_v1")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    profiles = parse_csv_strings(args.profiles)
    unknown = sorted(set(profiles) - set(line_in_degradation_profiles()))
    if unknown:
        raise ValueError(f"Unknown profiles: {', '.join(unknown)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    profile_rows = materialize_profiles(
        source_manifest=args.manifest,
        dataset_root=args.dataset_root,
        profiles=profiles,
        audio_out_dir=args.audio_out_dir,
        manifest_out_dir=args.manifest_out_dir,
        seed=args.seed,
    )
    write_csv(args.out_dir / "degradation_profiles.csv", profile_rows)

    pitch_summary: list[dict[str, object]] = []
    if not args.skip_pitch:
        pitch_summary = run_pitch_benchmarks(
            profiles=profile_rows,
            algorithms=parse_csv_strings(args.pitch_algorithms),
            limit=args.limit,
            out_dir=args.out_dir,
            target_sr=args.pitch_target_sr,
            trim_edges_ms=args.pitch_trim_edges_ms,
            fmax=args.pitch_fmax,
        )
        write_csv(args.out_dir / "degradation_pitch_summary.csv", pitch_summary)
        write_json(args.out_dir / "degradation_pitch_summary.json", pitch_summary)
    else:
        pitch_summary = load_existing_summary(args.out_dir / "degradation_pitch_summary.csv")

    score_summary: list[dict[str, object]] = []
    if not args.skip_score_window:
        score_summary = run_score_window_benchmarks(
            profiles=profile_rows,
            out_dir=args.out_dir,
            algorithms=args.score_algorithms,
            verifier_methods=args.score_verifier_methods,
            windows_s=args.score_windows_s,
            target_sr=args.score_target_sr,
            limit=args.limit,
            pitch_duration_s=args.score_pitch_duration_s,
        )
        write_csv(args.out_dir / "degradation_score_window_summary.csv", score_summary)
        write_json(args.out_dir / "degradation_score_window_summary.json", score_summary)
    else:
        score_summary = load_existing_summary(args.out_dir / "degradation_score_window_summary.csv")

    best_rows = aggregate_best_rows(
        profile_rows=profile_rows,
        pitch_summary=pitch_summary,
        score_summary=score_summary,
        primary_window_s=args.score_primary_window_s,
        primary_verifier=args.score_primary_verifier,
    )
    write_csv(args.out_dir / "degradation_best_summary.csv", best_rows)
    write_plot(best_rows, args.out_dir / "degradation_summary.png")

    print(f"Wrote degradation benchmark to {args.out_dir.resolve()}")
    print("profile,best_exact_midi,score_window_combined_80ms")
    for row in best_rows:
        best = _float_or_none(row.get("best_exact_midi_accuracy"))
        score = _float_or_none(row.get("score_window_combined_hit_80ms"))
        best_text = "" if best is None else f"{100.0 * best:.2f}%"
        score_text = "" if score is None else f"{100.0 * score:.2f}%"
        print(f"{row['profile']},{best_text},{score_text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
