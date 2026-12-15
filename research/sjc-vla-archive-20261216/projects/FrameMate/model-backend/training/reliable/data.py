"""Frozen photographer-level splits and camera geometry for B10."""

import hashlib
import json
from pathlib import Path

from PIL import Image

from training.subject import world

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "artifacts/b10"


def manifest(split):
    file = "second_holdout.json" if split == "blind2" else "photos.json"
    return [r for r in json.loads((HERE / file).read_text()) if r["split"] == split]


def read_photo(row):
    if row["url"].split("/")[-2] == "validation":
        return world.read_photo(row)
    path = CACHE / "images" / (row["id"] + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed JPEG for {row['id']}")
    with Image.open(path) as photo:
        return photo.convert("RGB")


def jitter(row):
    """Four complete poses around the intact start, including near sensor boundaries."""
    _, poses = world.starts(row)
    x, y, right, bottom = poses["full"]
    w, h = right - x, bottom - y
    dx, dy = max(1, round(0.012 * w)), max(1, round(0.012 * h))
    box = world.pixel_box(row)
    # Pick the first feasible small rectangle inside the source and outside the subject.
    for sx in (1, -1):
        for sy in (1, -1):
            views = [
                (
                    x + a * dx * sx,
                    y + b * dy * sy,
                    right + a * dx * sx,
                    bottom + b * dy * sy,
                )
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))
            ]
            if all(
                v[0] >= 0
                and v[1] >= 0
                and v[2] <= row["size"][0]
                and v[3] <= row["size"][1]
                and world.visible(box, v) >= 0.99999
                for v in views
            ):
                return views
    raise ValueError(f"No full four-frame jitter for {row['id']}")
