import numpy as np
import pytest
from framing.composition import CompositionModel
from framing.pipeline import Analyzer


@pytest.mark.parametrize("direction", ["left", "right", "up", "down", "hold"])
def test_edge_guidance_uses_unbounded_upload_coordinates(direction):
    model = CompositionModel.__new__(CompositionModel)
    model.alignment = None
    model.selector = "baseline"
    model.ranking_weights = None
    chosen = [-0.16, 0.04, 0.89, 0.96]
    model.predict = lambda rgb, spatial=False: (
        [([0, 0, 1, 1], 0.8), (chosen, 0.7)],
        None,
    )
    result = model(None, preferred_direction=direction)
    assert result["direction"] == direction
    b = result["box"]
    if direction == "left":
        assert list(b.values()) == chosen
    if direction == "right":
        assert b["right"] > 1
    if direction == "up":
        assert b["top"] < 0
    if direction == "down":
        assert b["bottom"] > 1


def test_subject_inference_only_sees_current_frame_after_scene_acceptance():
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    seen = []

    def subject(frame):
        assert frame is rgb
        seen.append(frame.shape)
        return "right"

    def compose(frame, preferred_direction=None):
        assert frame is rgb
        return {
            "direction": preferred_direction or "hold",
            "box": dict(left=0, top=0, right=1, bottom=1),
        }

    for result, expected in [
        ({"reason": "no_subject"}, "no_guidance"),
        ({"scene": "night"}, "hold"),
        ({"scene": "portrait"}, "right"),
    ]:
        body = Analyzer(compose, lambda frame: result, subject)(rgb)
        assert body.get("direction", body["status"]) == expected
    assert len(seen) == 1


def test_new_default_keeps_explicit_legacy_experiments_reproducible():
    from framing.pipeline import subject_mode

    assert subject_mode({}) == "reliable"
    assert subject_mode({"FRAMEMATE_SUBJECT": "subject"}) == "subject"
    assert subject_mode({"FRAMEMATE_SUBJECT": "baseline"}) == "baseline"
    assert subject_mode({"FRAMEMATE_COMPOSITION_RANKER": "simple"}) == "baseline"
    assert (
        subject_mode(
            {"FRAMEMATE_SCENE_CALIBRATION": "baseline", "FRAMEMATE_SUBJECT": "subject"}
        )
        == "subject"
    )
