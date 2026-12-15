import numpy as np
import pytest

from framing.pipeline import Analyzer


FRAME = np.zeros((12, 16, 3), dtype=np.uint8)


@pytest.mark.parametrize("reason", ["low_light", "no_subject", "low_confidence"])
def test_scene_abstention(reason):
    def unexpected(_):
        pytest.fail("Rejected scenes must skip UNIC")

    assert Analyzer(unexpected, lambda rgb: {"reason": reason})(FRAME) == {
        "status": "no_guidance", "reason": reason
    }


def test_composition_abstention():
    assert Analyzer(lambda rgb: None, lambda rgb: {"scene": "night"})(FRAME) == {
        "status": "no_guidance", "reason": "low_confidence"
    }


def test_scene_and_composition_use_same_frame():
    result = {"box": {"left": -0.2, "top": 0, "right": 0.8, "bottom": 1}, "direction": "left"}

    def composition(rgb):
        assert rgb is FRAME
        return result

    def scene(rgb):
        assert rgb is FRAME
        return {"scene": "landscape"}

    assert Analyzer(composition, scene)(FRAME) == {"status": "ok", "scene": "landscape", **result}
