import numpy as np
from training.reliable import data
from training.subject import world
from framing.pipeline import Analyzer


def test_jitter_is_full_and_distinct_on_all_registered_sources():
    previous = {
        r["author_id"].casefold()
        for s in ("train", "dev", "blind")
        for r in world.manifest(s)
    }
    old_sources = [r for s in ("train", "dev", "blind") for r in world.manifest(s)]
    photos = {r["id"] for r in old_sources}
    contents = {r["sha256"] for r in old_sources}
    for s in ("train", "dev", "blind", "blind2"):
        rows = data.manifest(s)
        ids = {r["author_id"] for r in rows}
        assert len(ids) == len(rows) and ids.isdisjoint(previous)
        previous.update(ids)
        for values, field in ((photos, "id"), (contents, "sha256")):
            batch = {r[field] for r in rows}
            assert len(batch) == len(rows) and batch.isdisjoint(values)
            values.update(batch)
        for r in rows:
            if r["kind"] == "other":
                continue
            vs = data.jitter(r)
            box = world.pixel_box(r)
            assert len(set(vs)) == 4 and all(
                world.visible(box, v) >= 0.99999 for v in vs
            )
            for a, b in zip(vs, vs[1:]):
                change = max(
                    abs(b[0] - a[0]) / (a[2] - a[0]), abs(b[1] - a[1]) / (a[3] - a[1])
                )
                assert 0.005 <= change <= 0.02


class Scope:
    scope_threshold = 0.9

    def predict(self, rgb):
        return "macro", 0.95, "right"


def test_only_semantic_rejections_can_be_rescued():
    def compose(frame, preferred_direction=None):
        return {
            "direction": preferred_direction,
            "box": dict(left=0.1, top=0, right=1.1, bottom=1),
        }

    analyzer = Analyzer(compose, lambda x: {"reason": "low_confidence"}, None, Scope())
    frame = np.random.default_rng(8).integers(0, 240, (160, 200, 3), dtype=np.uint8)
    assert analyzer(frame)["direction"] == "right"
    assert analyzer(np.zeros_like(frame))["status"] == "no_guidance"
    assert analyzer(np.full_like(frame, 120))["status"] == "no_guidance"


def test_edge_guidance_requires_contact_or_a_negative_margin():
    from framing.boundary import edge_direction

    foreground = np.zeros((24, 24), dtype=bool)
    foreground[2:12, 5:14] = True
    # A detached small region at the right edge is not the main subject.
    foreground[21, 23] = True
    scores = np.array([0.02, 0.99, 0.91, 0.01])
    margins = np.array([0.2, 0.04, 0.01, 0.5])
    assert edge_direction(scores, margins, foreground, 0.5) == "hold"
    foreground[:2, 5:14] = True
    assert edge_direction(scores, margins, foreground, 0.5) == "up"
    margins[1] = -0.02
    assert edge_direction(scores, margins, foreground, 0.5) == "right"


def test_move_preserves_space_on_the_opposite_side_of_the_subject():
    from framing.boundary import edge_direction

    foreground = np.zeros((24, 24), dtype=bool)
    foreground[:23, 5:18] = True
    scores = np.array([0.01, 0.02, 0.98, 0.02])
    margins = np.array([0.2, 0.2, -0.01, 0.07])
    assert edge_direction(scores, margins, foreground, 0.5) == "hold"
    foreground[17:] = False
    assert edge_direction(scores, margins, foreground, 0.5) == "up"
