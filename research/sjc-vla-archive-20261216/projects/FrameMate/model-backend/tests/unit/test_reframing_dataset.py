from collections import Counter, defaultdict
import json

import numpy as np
from PIL import Image
import pytest

from framing.jpeg import decode_rgb
from training.reframing import dataset


def test_geometry_reports_recovery_in_unclipped_upload_coordinates():
    reference = (100, 100, 300, 300)
    for view, expected_direction, expected_box in (
        ((150, 100, 350, 300), "left", (-.25, 0, .75, 1)),
        ((50, 100, 250, 300), "right", (.25, 0, 1.25, 1)),
        ((100, 150, 300, 350), "up", (0, -.25, 1, .75)),
        ((100, 50, 300, 250), "down", (0, .25, 1, 1.25)),
        ((150, 150, 250, 250), "hold", (-.5, -.5, 1.5, 1.5)),
    ):
        direction, box = dataset.target_in_view(reference, view)
        assert direction == expected_direction
        assert tuple(box.values()) == pytest.approx(expected_box)


def test_sequence_windows_and_labels_match_real_jpegs():
    # Each axis has a recognisable gradient. A transpose, flip or padded crop
    # would change decoded pixel values at these four independent locations.
    width, height = 721, 481
    yy, xx = np.mgrid[:height, :width]
    source = Image.fromarray(np.stack([32 + xx // 4, 32 + yy // 3, np.full_like(xx, 128)], axis=2).astype(np.uint8))
    row = {"id": 314, "author": "test"}
    sequences = defaultdict(list)
    kinds, directions, aspects = Counter(), set(), set()
    for meta, rgb, jpeg in dataset.photo_frames(row, source, "dev"):
        left, top, right, bottom = meta["view_px"]
        assert 0 <= left < right <= width and 0 <= top < bottom <= height
        h, w, _ = rgb.shape
        ax, ay = map(int, meta["aspect"].split(":"))
        assert w * ay == h * ax
        assert (right - left) * ay == (bottom - top) * ax
        assert max(h, w) == 480
        assert len(jpeg) <= 524288
        np.testing.assert_array_equal(rgb, decode_rgb(bytearray(jpeg)))
        for fx, fy in ((.1, .1), (.1, .9), (.9, .1), (.9, .9)):
            x, y = int(w * fx), int(h * fy)
            px, py = left + (right - left) * x / w, top + (bottom - top) * y / h
            np.testing.assert_allclose(rgb[y, x], (32 + px // 4, 32 + py // 3, 128), atol=4)
        kinds[meta["kind"]] += 1
        aspects.add(meta["aspect"])
        directions.add(meta["direction"])
        sequences[meta["sequence"].split("/")[-1]].append((meta, jpeg))

    assert kinds == {"translation": 8, "settle": 4, "zoom": 3, "edge": 4}
    assert aspects == {"4:3", "3:4", "1:1"}
    assert directions == {"left", "right", "up", "down", "hold"}
    for name in ("horizontal", "vertical"):
        poses = sequences[name]
        assert [m["step"] for m, _ in poses] == list(range(6))
        assert poses[2][1] == poses[3][1]
        assert poses[0][0]["direction"] != poses[-1][0]["direction"]
    for meta, _ in sequences["edges"]:
        assert any(value < 0 or value > 1 for value in meta["box"].values())
    zoom = [m for m, _ in sequences["zoom"]]
    assert all(m["direction"] == "hold" for m in zoom)
    assert zoom[0]["box"]["left"] > 0 and zoom[-1]["box"]["left"] < 0


def test_original_authors_never_cross_training_and_development_splits():
    train = dataset.selected_photos("train")
    dev = dataset.selected_photos("dev")
    assert (len(train), len(dev)) == (82, 30)
    for key in ("id", "author", "sha256"):
        assert {r[key] for r in train}.isdisjoint({r[key] for r in dev})
    old_blind = json.loads((dataset.SOURCE_MANIFEST.parent / "blind.json").read_bytes())
    history = json.loads(dataset.SOURCE_MANIFEST.read_bytes()) + old_blind
    new_blind = dataset.selected_photos("blind")
    for key in ("id", "author", "sha256"):
        assert {r[key] for r in history}.isdisjoint({r[key] for r in new_blind})
    with pytest.raises(ValueError, match="train, dev or blind"):
        dataset.selected_photos("test")
