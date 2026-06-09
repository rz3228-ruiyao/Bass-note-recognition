from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_inside_root(raw_path: str) -> Path:
    candidate = (ROOT / raw_path).resolve()
    root = ROOT.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Refusing path outside workspace root: {raw_path}") from exc
    return candidate


def destination_for(source: Path, archive_root: Path) -> Path:
    return archive_root / source.relative_to(ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Move registry-listed artifacts to an archive root. Defaults to dry-run; "
            "pass --execute to actually move files/directories."
        )
    )
    parser.add_argument("plan_csv", type=Path, help="CSV containing at least a path column.")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "_artifact_archive")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--allow-status",
        action="append",
        default=[],
        help="Only include rows with this status. Can be repeated. Empty means all rows in plan.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows for smoke testing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan_csv = args.plan_csv if args.plan_csv.is_absolute() else ROOT / args.plan_csv
    archive_root = args.archive_root if args.archive_root.is_absolute() else ROOT / args.archive_root
    archive_root = archive_root.resolve()
    manifest_path = args.manifest
    if manifest_path is None:
        suffix = "execute" if args.execute else "dry_run"
        manifest_path = plan_csv.with_name(f"{plan_csv.stem}_{suffix}_manifest.csv")
    elif not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path

    rows = read_rows(plan_csv)
    allowed = set(args.allow_status)
    selected: list[dict[str, str]] = []
    for row in rows:
        if allowed and row.get("status", "") not in allowed:
            continue
        selected.append(row)
        if args.limit is not None and len(selected) >= args.limit:
            break

    manifest: list[dict[str, object]] = []
    for row in selected:
        raw_path = row.get("path", "")
        if not raw_path:
            continue
        source = resolve_inside_root(raw_path)
        dest = destination_for(source, archive_root)
        action = "move" if args.execute else "dry_run"
        status = "missing"
        error = ""
        if source.exists():
            status = "planned"
            if args.execute:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        raise FileExistsError(f"Destination already exists: {dest}")
                    shutil.move(str(source), str(dest))
                    status = "moved"
                except Exception as exc:  # noqa: BLE001 - write failure into manifest.
                    status = "error"
                    error = str(exc)
        manifest.append(
            {
                "action": action,
                "status": status,
                "source": str(source),
                "destination": str(dest),
                "size_mb": row.get("size_mb", ""),
                "artifact_status": row.get("status", ""),
                "keep_reason": row.get("keep_reason", ""),
                "error": error,
            }
        )

    write_csv(manifest_path, manifest)
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "plan_csv": str(plan_csv),
        "archive_root": str(archive_root),
        "execute": args.execute,
        "rows": len(manifest),
        "by_status": {},
    }
    for row in manifest:
        summary["by_status"][str(row["status"])] = int(summary["by_status"].get(str(row["status"]), 0)) + 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote manifest to {manifest_path}")
    return 1 if any(row["status"] == "error" for row in manifest) else 0


if __name__ == "__main__":
    raise SystemExit(main())
