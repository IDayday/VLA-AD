"""Public, annotated subjects in an upright image. All geometry is client-side."""

import hashlib
import json
import math
from pathlib import Path

from PIL import Image

from training.reframing.closed_loop import VECTORS

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "artifacts/b09"
ASPECTS = ((4, 3), (3, 4), (1, 1))
COMPLETE = 0.98


def read_photo(row):
    path = CACHE / "images" / (row["id"] + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed source: {path}")
    with Image.open(path) as im:
        return im.convert("RGB")


def manifest(split):
    return [
        r for r in json.loads((HERE / "photos.json").read_text()) if r["split"] == split
    ]


def visible(box, view):
    x0, y0, x1, y1 = box
    a, b, c, d = view
    return (
        max(0, min(c, x1) - max(a, x0))
        * max(0, min(d, y1) - max(b, y0))
        / ((x1 - x0) * (y1 - y0))
    )


def pixel_box(row):
    w, h = row["size"]
    return tuple(x * n for x, n in zip(row["box"], (w, h, w, h), strict=True))


def make_starts(size, box, seed):
    """Return an intact and two recoverable one-edge crops; no out-of-image padding."""
    width, height = size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    for j in range(3):
        ax, ay = ASPECTS[(seed + j) % 3]
        unit = math.ceil(max(bw / ax, bh / ay) * 1.33)
        w, h = ax * unit, ay * unit
        if w > width or h > height or min(w, h) < 90:
            continue
        full_x = max(0, min(width - w, round((x0 + x1 - w) / 2)))
        full_y = max(0, min(height - h, round((y0 + y1 - h) / 2)))

        def frame(x, y):
            return (x, y, x + w, y + h)

        full = frame(full_x, full_y)
        if visible(box, full) < 0.999:
            continue
        horizontal = [
            ("left", frame(round(x0 + 0.22 * bw), full_y)),
            ("right", frame(round(x1 - 0.22 * bw) - w, full_y)),
        ]
        vertical = [
            ("up", frame(full_x, round(y0 + 0.22 * bh))),
            ("down", frame(full_x, round(y1 - 0.22 * bh) - h)),
        ]
        poses = {"full": full}
        for opts, flip in ((horizontal, (seed >> 2) & 1), (vertical, (seed >> 3) & 1)):
            for key, v in opts[::-1] if flip else opts:
                if (
                    0 <= v[0]
                    and 0 <= v[1]
                    and v[2] <= width
                    and v[3] <= height
                    and 0.75 <= visible(box, v) <= 0.81
                ):
                    poses[key] = v
                    break
        if len(poses) == 3:
            return (ax, ay), poses
    return None


def move(size, view, direction):
    """A physical sensor window clamps at the last legal pixel on each axis."""
    if direction not in VECTORS:
        return view
    a, b, c, d = view
    w, h = c - a, d - b
    dx, dy = VECTORS[direction]
    x = max(0, min(size[0] - w, a + dx * round(0.1 * w)))
    y = max(0, min(size[1] - h, b + dy * round(0.1 * h)))
    return x, y, x + w, y + h


def starts(row):
    return make_starts(row["size"], pixel_box(row), int(row["id"][:8], 16))
