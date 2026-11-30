"""Download one split of dataset_metadata.csv into data/demo/<spider_group>/<filename>.

Usage: uv run python scripts/download_demo_images.py [--split test] [--out data/demo]

Files that already exist are skipped, so the script can be re-run safely.
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def download(url: str, dest: Path) -> str | None:
    """Download url to dest. Returns an error message, or None on success."""
    if dest.exists():
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dsc-demo-downloader"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        Image.open(BytesIO(data)).verify()  # make sure it's a real image
    except Exception as exc:
        return f"{url}: {exc}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "dataset_metadata.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "demo")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    print(f"{len(rows)} images in split '{args.split}'")

    jobs = {(r["image_url"], args.out / r["spider_group"] / r["filename"]) for r in rows}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, url, dest) for url, dest in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            if err := fut.result():
                errors.append(err)
            if i % 50 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}")

    for err in errors:
        print("FAILED", err, file=sys.stderr)
    print(f"Done: {len(jobs) - len(errors)} ok, {len(errors)} failed")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
