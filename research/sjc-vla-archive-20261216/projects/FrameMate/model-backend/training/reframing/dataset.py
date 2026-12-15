"""Deterministic phone views of licensed photos with targets in JPEG coordinates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.composition.train import fetch_photo, partition

HERE = Path(__file__).resolve().parent
SOURCE_MANIFEST = HERE.parent / "composition/photos.json"
BLIND_MANIFEST = HERE / "blind.json"
CACHE = HERE.parents[1] / "artifacts/composition-train"
ASPECTS = ((4, 3), (3, 4), (1, 1))
LONG_EDGE = 480


def selected_photos(split, manifest=None):
    if split not in ("train", "dev", "blind"):
        raise ValueError("Use train, dev or blind")
    default_path = BLIND_MANIFEST if split == "blind" else SOURCE_MANIFEST
    path = Path(manifest) if manifest is not None else default_path
    rows = json.loads(path.read_bytes())
    if split == "blind":
        return rows
    return [row for row in rows if partition(row["author"]) == split]


def camera_moves(photo_id):
    # Counterbalance motion sign and aspect across source images. The id never enters the pixels.
    seed = hashlib.sha256(f"framemate-reframing-v1/{photo_id}".encode()).digest()
    aspects = [ASPECTS[(seed[0] + i) % 3] for i in range(3)]
    for axis, name in enumerate(("horizontal", "vertical")):
        sign = 1 if seed[axis + 1] % 2 else -1
        for step, displacement in enumerate((-.16, -.08, 0, 0, .08, .16)):
            offset = sign * displacement
            yield (name, step, aspects[axis], "settle" if displacement == 0 else "translation",
                   offset if axis == 0 else 0, offset if axis == 1 else 0, 1.)
    for step, scale in enumerate((1.18, 1., .78)):
        yield "zoom", step, aspects[2], "zoom", 0, 0, scale
    # Real sensor-window boundaries remove one side of the reference. No overlay or padding.
    for step, (dx, dy) in enumerate(((-.24, 0), (0, -.24), (.24, 0), (0, .24))):
        yield "edges", step, aspects[seed[3] % 3], "edge", dx, dy, .86


def window_geometry(size, aspect, dx, dy, scale):
    width, height = size
    ax, ay = aspect
    # Even-sized windows share an exact integer center at every zoom level.
    reference_units = 2 * int(.64 * min(width // ax, height // ay) / 2)
    view_units = 2 * round(reference_units * scale / 2)
    if min(reference_units, view_units) < 2:
        raise ValueError(f"Photo too small for reference and view windows: {size}")
    rw, rh = ax * reference_units, ay * reference_units
    vw, vh = ax * view_units, ay * view_units
    rx, ry = width // 2, height // 2
    vx, vy = rx + round(dx * rw), ry + round(dy * rh)
    reference = (rx - rw // 2, ry - rh // 2, rx + rw // 2, ry + rh // 2)
    view = (vx - vw // 2, vy - vh // 2, vx + vw // 2, vy + vh // 2)
    return reference, view


def target_in_view(reference, view):
    x, y, right, bottom = view
    width, height = right - x, bottom - y
    box = {
        "left": (reference[0] - x) / width,
        "top": (reference[1] - y) / height,
        "right": (reference[2] - x) / width,
        "bottom": (reference[3] - y) / height,
    }
    dx = reference[0] + reference[2] - x - right
    dy = reference[1] + reference[3] - y - bottom
    if dx == dy == 0:
        direction = "hold"
    elif abs(dx) >= abs(dy):
        direction = "left" if dx < 0 else "right"
    else:
        direction = "up" if dy < 0 else "down"
    return direction, box


def encode_view(photo, view, aspect):
    """Render exactly the clean, upright JPEG sent to the service."""
    ax, ay = aspect
    unit = LONG_EDGE // max(ax, ay)
    pixels = np.asarray(photo.crop(view).resize((unit * ax, unit * ay), Image.Resampling.LANCZOS))
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Cannot encode camera view")
    return encoded.tobytes()


def photo_frames(row, photo, split):
    for name, step, aspect, kind, dx, dy, scale in camera_moves(row["id"]):
        reference, view = window_geometry(photo.size, aspect, dx, dy, scale)
        direction, box = target_in_view(reference, view)
        encoded = encode_view(photo, view, aspect)
        bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        meta = {"photo": row["id"], "author": row["author"], "split": split,
                "sequence": f"{row['id']}/{name}", "step": step, "kind": kind,
                "direction": direction, "box": box, "aspect": f"{aspect[0]}:{aspect[1]}",
                "reference_px": reference, "view_px": view}
        yield meta, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), encoded


def iter_frames(split, *, manifest=None, directory=None):
    """Yield (metadata, RGB uint8 array, exact JPEG bytes) without writing derived frames."""
    cache = Path(directory) if directory is not None else CACHE
    cache.mkdir(parents=True, exist_ok=True)
    for row in selected_photos(split, manifest):
        photo = fetch_photo(row, cache)
        yield from photo_frames(row, photo, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "dev", "blind"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    directions, kinds, aspects = Counter(), Counter(), Counter()
    authors, photos, sequences = set(), set(), set()
    largest = 0
    digest = hashlib.sha256()
    for meta, rgb, jpeg in iter_frames(args.split, manifest=args.manifest, directory=args.directory):
        directions[meta["direction"]] += 1
        kinds[meta["kind"]] += 1
        aspects[meta["aspect"]] += 1
        authors.add(meta["author"])
        photos.add(meta["photo"])
        sequences.add(meta["sequence"])
        largest = max(largest, len(jpeg))
        digest.update(hashlib.sha256(jpeg).digest())
    print(json.dumps({"split": args.split, "authors": len(authors), "photos": len(photos),
                      "sequences": len(sequences), "frames": directions.total(), "directions": directions,
                      "kinds": kinds, "aspects": aspects, "max_jpeg_bytes": largest,
                      "jpeg_digest": digest.hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
