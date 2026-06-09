from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ArtifactRow:
    path: str
    kind: str
    status: str
    size_mb: float
    files: int
    last_write_time: str
    keep_reason: str
    can_regenerate: str
    report_ref: str = ""


def file_stats(path: Path) -> tuple[int, int, float]:
    if path.is_file():
        return 1, path.stat().st_size, path.stat().st_mtime

    files = 0
    size = 0
    newest = path.stat().st_mtime
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        try:
            stat = child.stat()
        except OSError:
            continue
        files += 1
        size += stat.st_size
        newest = max(newest, stat.st_mtime)
    return files, size, newest


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def iso_from_mtime(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, tz=timezone.utc).astimezone().isoformat(timespec="seconds")


def has_file(path: Path, patterns: tuple[str, ...]) -> bool:
    return any(path.glob(pattern) for pattern in patterns)


def classify_data(path: Path) -> tuple[str, str, str]:
    name = path.name.lower()
    rel_path = rel(path).lower()

    if "annotation_review" in rel_path:
        if has_file(path, ("*.sv", "**/*.sv")):
            return "active", "manual annotation workspace with Sonic Visualiser sessions", "no"
        return "archive", "unannotated audio review pool; keep outside active workspace", "no"

    if name == "raw":
        return "active", "core raw benchmark datasets", "no"

    if name.startswith("bass_audio_pool"):
        return "archive", "download/source audio pool; likely duplicated into annotation_review", "no"

    if name in {"line_in", "line_in_normalized"}:
        return "active", "real line-in evaluation data", "no"

    if "manifest" in name:
        return "active", "small manifest used to reproduce experiments", "yes"

    if name.startswith("synth_modo") or name.startswith("synth_residual"):
        if "smoke" in name:
            return "discardable", "smoke synthetic data can be regenerated", "yes"
        return "reproducible", "generated synthetic audio; keep generator and manifest, archive wavs", "yes"

    if "degraded" in name:
        return "reproducible", "generated degraded audio; keep manifests and generator", "yes"

    if name in {"filobass", "neuralacid"}:
        return "archive", "external/reference dataset not current mainline", "no"

    return "candidate", "unclassified data artifact; review before moving", "unknown"


ACTIVE_MODELS = {
    "blind_onset_detector_v1.joblib",
    "onset_suppressor_telefunken001_w025_v1.joblib",
    "onset_suppressor_telefunken001_004_noisei_v1.joblib",
    "base_onset_cwsi_candidate_v1_2026_06_09.joblib",
    "onset_suppressor_newbase_cwsi_candidate_v1_2026_06_09.joblib",
    "pitch_candidate_scorer_mainline_decay_aware_v1.joblib",
    "pitch_candidate_ranker_local_ioi_v2.joblib",
}


def classify_model(path: Path) -> tuple[str, str, str]:
    name = path.name
    lower = name.lower()

    if name in ACTIVE_MODELS:
        return "active", "current mainline/candidate model referenced by recent reports", "yes"

    if "native" in lower:
        return "archive", "native-sample-rate TELEFUNKEN variant rejected for staged 22050 mainline", "yes"

    if lower.startswith("microbatch_note_count_") or lower.startswith("microbatch_count_"):
        if "noleak" in lower or "rankscore" in lower or "guitar_w010_balanced" in lower:
            return "diagnostic", "microbatch/count experimental model with documented analysis value", "yes"
        return "archive", "older microbatch/count variant superseded by later experiments", "yes"

    if "selector" in lower or "ranker" in lower:
        return "diagnostic", "selector/ranker experiment; keep only if report-referenced", "yes"

    if "mel_attack" in lower or "attack_region" in lower:
        return "diagnostic", "experimental detector/feature source, not default mainline", "yes"

    if lower.startswith("blind_onset_detector") or lower.startswith("normalized_onset"):
        return "candidate", "base onset detector variant; compare before archiving", "yes"

    if "onset_suppressor" in lower:
        return "candidate", "onset suppressor variant; compare against current default before archiving", "yes"

    return "candidate", "unclassified model artifact; review before moving", "unknown"


def report_ref_for_name(name: str, docs: list[Path]) -> str:
    needle = name.lower()
    refs: list[str] = []
    for doc in docs:
        try:
            text = doc.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        if needle in text:
            refs.append(rel(doc))
        if len(refs) >= 3:
            break
    return "; ".join(refs)


def classify_result(path: Path, docs: list[Path]) -> tuple[str, str, str, str]:
    name = path.name
    lower = name.lower()
    report_ref = report_ref_for_name(name, docs)

    if report_ref:
        base_status = "diagnostic"
        reason = "referenced by docs; keep summary or archive with report link"
    else:
        base_status = "archive"
        reason = "not directly referenced by docs; likely old experiment output"

    if lower.startswith(("idmt_normal_newbase", "idmt_all_newbase", "recog_test_1_newbase", "recog_test_2_newbase", "recog_test_3_newbase")):
        return "candidate", "latest new-base evaluation branch", "yes", report_ref

    if lower.startswith("fp_bucket_deltas_base_onset_cwsi"):
        return "candidate", "latest FP bucket delta for new-base branch", "yes", report_ref

    if "telefunken" in lower and "2026_06_09" in lower:
        return "candidate", "recent TELEFUNKEN annotation/model evaluation", "yes", report_ref

    if lower.startswith("external_mt3_infer_checkpoints"):
        return "archive", "large external checkpoint output, not active mainline", "unknown", report_ref

    if "smoke" in lower:
        return "discardable", "smoke/debug run; can be regenerated", "yes", report_ref

    if "sweep" in lower or "grid" in lower or "dynamic_windows" in lower:
        return "archive", "large parameter sweep/grid output; keep report summaries only", "yes", report_ref

    return base_status, reason, "unknown", report_ref


def write_csv(path: Path, rows: Iterable[ArtifactRow]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ArtifactRow.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def scan_data() -> list[ArtifactRow]:
    data_root = ROOT / "data"
    if not data_root.exists():
        return []
    rows: list[ArtifactRow] = []
    for path in sorted(data_root.iterdir(), key=lambda p: p.name.lower()):
        files, size, newest = file_stats(path)
        status, reason, can_regenerate = classify_data(path)
        rows.append(
            ArtifactRow(
                path=rel(path),
                kind="data_dir" if path.is_dir() else "data_file",
                status=status,
                size_mb=round(size / 1024 / 1024, 3),
                files=files,
                last_write_time=iso_from_mtime(newest),
                keep_reason=reason,
                can_regenerate=can_regenerate,
            )
        )
    return rows


def scan_models(docs: list[Path]) -> list[ArtifactRow]:
    model_root = ROOT / "models"
    if not model_root.exists():
        return []
    rows: list[ArtifactRow] = []
    for path in sorted(model_root.rglob("*.joblib"), key=lambda p: rel(p).lower()):
        files, size, newest = file_stats(path)
        status, reason, can_regenerate = classify_model(path)
        rows.append(
            ArtifactRow(
                path=rel(path),
                kind="model",
                status=status,
                size_mb=round(size / 1024 / 1024, 3),
                files=files,
                last_write_time=iso_from_mtime(newest),
                keep_reason=reason,
                can_regenerate=can_regenerate,
                report_ref=report_ref_for_name(path.name, docs),
            )
        )
    return rows


def scan_results(docs: list[Path]) -> list[ArtifactRow]:
    results_root = ROOT / "results"
    if not results_root.exists():
        return []
    rows: list[ArtifactRow] = []
    for path in sorted((p for p in results_root.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        files, size, newest = file_stats(path)
        status, reason, can_regenerate, report_ref = classify_result(path, docs)
        rows.append(
            ArtifactRow(
                path=rel(path),
                kind="result_dir",
                status=status,
                size_mb=round(size / 1024 / 1024, 3),
                files=files,
                last_write_time=iso_from_mtime(newest),
                keep_reason=reason,
                can_regenerate=can_regenerate,
                report_ref=report_ref,
            )
        )
    return rows


def summarize(rows: list[ArtifactRow]) -> dict[str, object]:
    by_status: dict[str, dict[str, float | int]] = {}
    for row in rows:
        entry = by_status.setdefault(row.status, {"files": 0, "size_mb": 0.0, "artifacts": 0})
        entry["files"] = int(entry["files"]) + row.files
        entry["size_mb"] = float(entry["size_mb"]) + row.size_mb
        entry["artifacts"] = int(entry["artifacts"]) + 1
    for entry in by_status.values():
        entry["size_mb"] = round(float(entry["size_mb"]), 3)
    return by_status


def top_rows(rows: list[ArtifactRow], count: int = 20) -> list[dict[str, object]]:
    return [
        {
            "path": row.path,
            "status": row.status,
            "size_mb": row.size_mb,
            "files": row.files,
            "keep_reason": row.keep_reason,
        }
        for row in sorted(rows, key=lambda item: item.size_mb, reverse=True)[:count]
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build non-destructive project artifact registries.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "reports" / "project_environment_registry_2026_06_10",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    docs = sorted((ROOT / "docs").glob("*.md")) if (ROOT / "docs").exists() else []

    data_rows = scan_data()
    model_rows = scan_models(docs)
    result_rows = scan_results(docs)

    write_csv(out_dir / "data_artifact_index.csv", data_rows)
    write_csv(out_dir / "model_registry.csv", model_rows)
    write_csv(out_dir / "result_registry.csv", result_rows)

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(ROOT),
        "counts": {
            "data_artifacts": len(data_rows),
            "models": len(model_rows),
            "result_dirs": len(result_rows),
        },
        "by_area_status": {
            "data": summarize(data_rows),
            "models": summarize(model_rows),
            "results": summarize(result_rows),
        },
        "top_data": top_rows(data_rows),
        "top_models": top_rows(model_rows),
        "top_results": top_rows(result_rows),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote project environment registry to {out_dir}")
    print(json.dumps(summary["by_area_status"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
