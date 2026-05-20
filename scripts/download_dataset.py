from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import urllib.request


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    name: str
    url: str
    md5: str
    size: str
    source: str


DATASETS = {
    "idmt-bass-isolated": DatasetInfo(
        key="idmt-bass-isolated",
        name="IDMT-SMT-Bass Dataset",
        url="https://zenodo.org/records/7188892/files/IDMT-SMT-BASS.zip?download=1",
        md5="884d77260aaaa3df7557f77a6b3aef18",
        size="1.6 GB",
        source="https://zenodo.org/records/7188892",
    ),
    "idmt-bass-single-track": DatasetInfo(
        key="idmt-bass-single-track",
        name="IDMT-SMT-Bass-Single-Track Dataset",
        url="https://zenodo.org/records/7544099/files/IDMT-SMT-BASS-SINGLE-TRACKS.zip?download=1",
        md5="c85540c664e8b13badd86880bacf11fa",
        size="20.5 MB",
        source="https://zenodo.org/records/7544099",
    ),
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "bass-pitch-recog/0.1"})
    with urllib.request.urlopen(request) as response, output.open("wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            received += len(chunk)
            if total:
                pct = 100.0 * received / total
                print(f"\r{received / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public bass datasets used by the benchmark.")
    parser.add_argument("dataset", choices=sorted(DATASETS), help="Dataset key to download.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Output directory.")
    parser.add_argument("--skip-md5", action="store_true", help="Skip checksum verification.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    info = DATASETS[args.dataset]
    output = args.out_dir / Path(info.url.split("/files/", 1)[1].split("?", 1)[0]).name
    print(f"Downloading {info.name} ({info.size})")
    print(f"Source: {info.source}")
    print(f"Output: {output.resolve()}")
    try:
        download(info.url, output)
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        print("Open the source URL in a browser if Zenodo blocks scripted downloads on this network.", file=sys.stderr)
        return 1

    if not args.skip_md5:
        actual = md5sum(output)
        if actual != info.md5:
            print(f"MD5 mismatch: expected {info.md5}, got {actual}", file=sys.stderr)
            return 2
        print(f"MD5 verified: {actual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
