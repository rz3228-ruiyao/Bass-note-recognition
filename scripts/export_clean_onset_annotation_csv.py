from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import read_audio, slice_audio
from bass_pitch.onset_ml import load_onset_model
from bass_pitch.onset_suppressor import detect_onsets_with_suppressor, load_suppressor_model


DEFAULT_ONSET_MODEL = ROOT / "models" / "blind_onset_detector_v1.joblib"
DEFAULT_SUPPRESSOR_MODEL = ROOT / "models" / "onset_suppressor_telefunken001_w025_v1.joblib"
DEFAULT_FEATURE_ONSET_MODEL = ROOT / "models" / "onset_ml_model_benchmark_real_aug_no_recog2_v1" / "random_forest.joblib"
ANNOTATION_ROOT = ROOT / "data" / "annotation_review"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a clean Sonic Visualiser onset annotation CSV. "
            "The main output is the only file written by default: no header, time,label rows, label always c."
        )
    )
    parser.add_argument("audio", type=Path, help="Audio file to annotate.")
    parser.add_argument("--out-csv", type=Path, required=True, help="Single CSV to import into Sonic Visualiser.")
    parser.add_argument("--onset-model", type=Path, default=DEFAULT_ONSET_MODEL)
    parser.add_argument("--suppressor-model", type=Path, default=DEFAULT_SUPPRESSOR_MODEL)
    parser.add_argument("--feature-onset-model", type=Path, default=DEFAULT_FEATURE_ONSET_MODEL)
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--proposal-threshold", type=float, default=0.70)
    parser.add_argument("--proposal-min-separation-s", type=float, default=0.06)
    parser.add_argument("--suppressor-threshold", type=float, default=0.05)
    parser.add_argument("--start-s", type=float, default=0.0, help="Optional segment start. Output times stay absolute.")
    parser.add_argument("--end-s", type=float, default=None, help="Optional segment end. Output times stay absolute.")
    parser.add_argument(
        "--diagnostic-csv",
        type=Path,
        default=None,
        help="Optional diagnostic CSV. Must not be placed inside data/annotation_review.",
    )
    return parser.parse_args()


def resolve_workspace_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def write_time_label_csv(path: Path, times_s: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for time_s in times_s:
            writer.writerow([f"{time_s:.6f}", "c"])


def write_diagnostic_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if is_inside(path, ANNOTATION_ROOT):
        raise ValueError(f"Diagnostic CSV must not be written inside annotation workspace: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["time_s", "score", "base_onset_score", "suppressor_keep_score"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    audio_path = resolve_workspace_path(args.audio).resolve()
    out_csv = resolve_workspace_path(args.out_csv).resolve()
    onset_model_path = resolve_workspace_path(args.onset_model).resolve()
    suppressor_model_path = resolve_workspace_path(args.suppressor_model).resolve()
    feature_model_path = resolve_workspace_path(args.feature_onset_model).resolve()

    if args.diagnostic_csv is not None and is_inside(resolve_workspace_path(args.diagnostic_csv), ANNOTATION_ROOT):
        raise ValueError("--diagnostic-csv must not be inside data/annotation_review")

    sr, y = read_audio(audio_path, target_sr=int(args.target_sr), mono=True)
    segment_start_s = max(0.0, float(args.start_s or 0.0))
    segment = slice_audio(y, sr, start_s=segment_start_s, end_s=args.end_s)

    onset_bundle = load_onset_model(onset_model_path)
    suppressor_bundle = load_suppressor_model(suppressor_model_path)
    feature_onset_bundle = load_onset_model(feature_model_path) if feature_model_path.exists() else None

    detections = detect_onsets_with_suppressor(
        segment,
        sr,
        onset_bundle,
        suppressor_bundle,
        proposal_threshold=float(args.proposal_threshold),
        proposal_min_separation_s=float(args.proposal_min_separation_s),
        keep_threshold=float(args.suppressor_threshold),
        feature_onset_bundle=feature_onset_bundle,
    )
    times_s = sorted(segment_start_s + float(detection.time_s) for detection in detections)
    write_time_label_csv(out_csv, times_s)

    if args.diagnostic_csv is not None:
        diagnostic_rows = []
        for time_s, detection in zip(times_s, sorted(detections, key=lambda item: item.time_s)):
            metadata = detection.metadata or {}
            diagnostic_rows.append(
                {
                    "time_s": f"{time_s:.6f}",
                    "score": f"{float(detection.score):.6f}",
                    "base_onset_score": metadata.get("base_onset_score", ""),
                    "suppressor_keep_score": metadata.get("suppressor_keep_score", ""),
                }
            )
        write_diagnostic_csv(resolve_workspace_path(args.diagnostic_csv).resolve(), diagnostic_rows)

    print(f"Wrote {len(times_s)} c-tag onset annotations to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
