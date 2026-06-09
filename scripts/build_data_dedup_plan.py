from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".aif", ".aiff"}


@dataclass(frozen=True)
class AudioFile:
    path: Path
    relpath: str
    area: str
    size_bytes: int
    parent_has_sv: bool
    parent_sv_count: int


def iter_audio_files(path: Path) -> Iterable[Path]:
    if not path.exists():
        return
    for item in path.rglob("*"):
        if item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS:
            yield item


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def has_sv_in_parent(path: Path) -> tuple[bool, int]:
    sv_files = list(path.parent.glob("*.sv"))
    return bool(sv_files), len(sv_files)


def describe_audio(path: Path, root: Path, source_dir: Path, annotation_dir: Path) -> AudioFile:
    resolved = path.resolve()
    if resolved.is_relative_to(source_dir):
        area = "source_pool"
    elif resolved.is_relative_to(annotation_dir):
        area = "annotation_review"
    else:
        area = "other"
    parent_has_sv, parent_sv_count = has_sv_in_parent(resolved)
    return AudioFile(
        path=resolved,
        relpath=resolved.relative_to(root).as_posix(),
        area=area,
        size_bytes=resolved.stat().st_size,
        parent_has_sv=parent_has_sv,
        parent_sv_count=parent_sv_count,
    )


def recommendation_for(file_info: AudioFile, group: list[AudioFile]) -> str:
    areas = {item.area for item in group}
    has_annotated_copy = any(item.area == "annotation_review" and item.parent_has_sv for item in group)
    has_annotation_copy = any(item.area == "annotation_review" for item in group)

    if file_info.area == "annotation_review" and file_info.parent_has_sv:
        return "protect: annotation audio next to Sonic Visualiser session"
    if file_info.area == "source_pool" and has_annotated_copy:
        return "archive_candidate: duplicate of annotated review audio; replace with manifest/link only after SV paths are checked"
    if file_info.area == "source_pool" and has_annotation_copy:
        return "archive_candidate: duplicate of annotation workspace audio; safe only after annotation workflow path check"
    if file_info.area == "annotation_review":
        return "review: annotation workspace copy has no SV session in same folder"
    if "source_pool" in areas and len(areas) == 1:
        return "review: duplicate within source pool"
    return "review"


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a read-only duplicate-audio plan for data cleanup.")
    parser.add_argument("--root", default=".", help="Workspace root.")
    parser.add_argument("--source-dir", default="data/bass_audio_pool_2026_06_08")
    parser.add_argument("--annotation-dir", default="data/annotation_review")
    parser.add_argument("--out-dir", default="reports/data_dedup_plan_2026_06_10")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source_dir = (root / args.source_dir).resolve()
    annotation_dir = (root / args.annotation_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[AudioFile] = []
    for base in (source_dir, annotation_dir):
        for audio_path in iter_audio_files(base):
            candidates.append(describe_audio(audio_path, root, source_dir, annotation_dir))

    by_size: dict[int, list[AudioFile]] = defaultdict(list)
    for item in candidates:
        by_size[item.size_bytes].append(item)

    hash_rows: list[dict[str, object]] = []
    duplicate_groups: dict[str, list[AudioFile]] = {}
    hashed_count = 0
    hashed_size_bytes = 0

    for size_bytes, group in by_size.items():
        if len(group) < 2:
            continue
        by_hash: dict[str, list[AudioFile]] = defaultdict(list)
        for item in group:
            file_hash = sha256_file(item.path)
            hashed_count += 1
            hashed_size_bytes += item.size_bytes
            by_hash[file_hash].append(item)
            hash_rows.append(
                {
                    "path": item.relpath,
                    "area": item.area,
                    "size_bytes": item.size_bytes,
                    "sha256": file_hash,
                    "parent_has_sv": item.parent_has_sv,
                    "parent_sv_count": item.parent_sv_count,
                }
            )
        for file_hash, hash_group in by_hash.items():
            if len(hash_group) > 1:
                duplicate_groups[file_hash] = hash_group

    duplicate_rows: list[dict[str, object]] = []
    source_pool_archive_rows: list[dict[str, object]] = []
    duplicate_audio_bytes = 0
    duplicate_source_pool_archive_candidate_bytes = 0
    for group_index, (file_hash, group) in enumerate(sorted(duplicate_groups.items()), start=1):
        group_sorted = sorted(group, key=lambda item: (item.area, item.relpath))
        canonical = next((item for item in group_sorted if item.area == "annotation_review" and item.parent_has_sv), group_sorted[0])
        duplicate_audio_bytes += sum(item.size_bytes for item in group_sorted[1:])
        for item in group_sorted:
            recommendation = recommendation_for(item, group_sorted)
            if item.area == "source_pool" and recommendation.startswith("archive_candidate"):
                duplicate_source_pool_archive_candidate_bytes += item.size_bytes
                source_pool_archive_rows.append(
                    {
                        "path": item.relpath,
                        "size_mb": round(item.size_bytes / 1024 / 1024, 3),
                        "sha256": file_hash,
                        "duplicate_of": canonical.relpath,
                        "duplicate_of_parent_has_sv": canonical.parent_has_sv,
                        "recommendation": recommendation,
                    }
                )
            duplicate_rows.append(
                {
                    "group_id": group_index,
                    "sha256": file_hash,
                    "path": item.relpath,
                    "area": item.area,
                    "size_mb": round(item.size_bytes / 1024 / 1024, 3),
                    "canonical_path": canonical.relpath,
                    "parent_has_sv": item.parent_has_sv,
                    "parent_sv_count": item.parent_sv_count,
                    "recommendation": recommendation,
                }
            )

    write_csv(
        out_dir / "hashed_audio_candidates.csv",
        hash_rows,
        ["path", "area", "size_bytes", "sha256", "parent_has_sv", "parent_sv_count"],
    )
    write_csv(
        out_dir / "duplicate_audio_plan.csv",
        duplicate_rows,
        [
            "group_id",
            "sha256",
            "path",
            "area",
            "size_mb",
            "canonical_path",
            "parent_has_sv",
            "parent_sv_count",
            "recommendation",
        ],
    )
    write_csv(
        out_dir / "source_pool_archive_candidates.csv",
        source_pool_archive_rows,
        ["path", "size_mb", "sha256", "duplicate_of", "duplicate_of_parent_has_sv", "recommendation"],
    )

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(root),
        "source_dir": str(source_dir.relative_to(root)),
        "annotation_dir": str(annotation_dir.relative_to(root)),
        "audio_files_scanned": len(candidates),
        "hashed_files": hashed_count,
        "hashed_size_mb": round(hashed_size_bytes / 1024 / 1024, 3),
        "duplicate_hash_groups": len(duplicate_groups),
        "duplicate_rows": len(duplicate_rows),
        "source_pool_archive_candidates": len(source_pool_archive_rows),
        "duplicate_audio_size_mb_excluding_one_per_group": round(duplicate_audio_bytes / 1024 / 1024, 3),
        "source_pool_archive_candidate_size_mb": round(duplicate_source_pool_archive_candidate_bytes / 1024 / 1024, 3),
        "outputs": {
            "hashed_audio_candidates": str((out_dir / "hashed_audio_candidates.csv").relative_to(root)),
            "duplicate_audio_plan": str((out_dir / "duplicate_audio_plan.csv").relative_to(root)),
            "source_pool_archive_candidates": str((out_dir / "source_pool_archive_candidates.csv").relative_to(root)),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
