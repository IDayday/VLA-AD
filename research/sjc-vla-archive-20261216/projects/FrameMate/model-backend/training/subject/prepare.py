"""Restore exactly the Open Images JPEGs named in the B09 manifest."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.subject.world import CACHE, HERE


def fetch(row, directory=None):
    path = (CACHE / "images" if directory is None else directory) / (row["id"] + ".jpg")
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
        return
    request = Request(
        row["url"], headers={"User-Agent": "FrameMate licensed dataset verification"}
    )
    with urlopen(request, timeout=30) as response:
        data = response.read(3500001)
    if len(data) > 3500000 or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected JPEG for {row['id']}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        temporary = Path(f.name)
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("train", "dev", "blind", "all"), default="all"
    )
    args = parser.parse_args()
    rows = [
        r
        for r in json.loads((HERE / "photos.json").read_text())
        if args.split in ("all", r["split"])
    ]
    (CACHE / "images").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, rows))
    print(f"Verified {len(rows)} JPEGs")
