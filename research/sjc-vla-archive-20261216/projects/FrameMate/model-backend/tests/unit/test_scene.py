import numpy as np
import pytest

from framing.scene import PROMPTS, quality_reason, scene_from_scores


@pytest.mark.parametrize("brightness,reason", [(8, "low_light"), (160, "no_subject")])
def test_uninformative_exposures(brightness, reason):
    frame = np.full((96, 128, 3), brightness, np.uint8)
    assert quality_reason(frame) == reason


def test_low_median_can_be_a_well_exposed_night_scene():
    frame = np.full((128, 128, 3), 10, np.uint8)
    frame[::8, ::8] = 240
    assert quality_reason(frame) is None


def test_smooth_gradient_has_no_distinct_subject():
    gray = np.broadcast_to(np.arange(128, dtype=np.uint8) + 55, (128, 128))
    assert quality_reason(np.repeat(gray[..., None], 3, axis=2)) == "no_subject"


@pytest.mark.parametrize("label", PROMPTS)
def test_clear_semantic_match(label):
    scores = np.full(len(PROMPTS), 0.15)
    scores[list(PROMPTS).index(label)] = 0.30
    field = "reason" if label in {"no_subject", "low_confidence"} else "scene"
    assert scene_from_scores(scores) == {field: label}


@pytest.mark.parametrize("peaks", [(0.12, 0.15), (0.249, 0.255)])
def test_weak_or_ambiguous_semantics(peaks):
    scores = np.array([*peaks, 0.10, 0.10, 0.10, 0.10])
    assert scene_from_scores(scores) == {"reason": "low_confidence"}


def test_landscape_head_only_rescues_plausible_semantic_abstentions():
    from framing.scene import calibrated_scene

    scores = np.array([0.21, 0.24, 0.14, 0.15, 0.13, 0.245])
    assert calibrated_scene(scores, 1.5) == {"scene": "landscape"}
    assert calibrated_scene(scores, 0.0) == {"reason": "low_confidence"}
    scores[-1] = 0.35
    assert calibrated_scene(scores, 5.0) == {"reason": "low_confidence"}
    scores[0] = 0.40
    assert calibrated_scene(scores, 5.0) == {"scene": "portrait"}
