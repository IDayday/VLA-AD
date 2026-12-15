"""Recover the frozen JPEGs from Open Images and verify their recorded digests."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.subject.prepare import fetch
from training.reliable.data import CACHE, manifest

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=("train", "dev", "blind", "blind2", "all"), default="all"
    )
    args = p.parse_args()
    splits = (
        ("train", "dev", "blind", "blind2") if args.split == "all" else (args.split,)
    )
    rows = [r for s in splits for r in manifest(s)]
    directory = CACHE / "images"
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(partial(fetch, directory=directory), rows))
    print(f"{len(rows)} source JPEGs verified")
