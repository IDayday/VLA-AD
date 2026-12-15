import numpy as np
from PIL import Image
import pytest

from training.reframing.closed_loop import CameraRun, STARTS, aspect_for
from training.reframing.dataset import camera_moves, photo_frames


def result(signal):
    if signal == "no_guidance":
        return {"status": "no_guidance", "reason": "no_subject"}
    return {"status": "ok", "direction": signal}


@pytest.fixture
def photo():
    yy, xx = np.indices((479, 641))
    return Image.fromarray(np.stack((xx % 255, yy % 255, (xx + yy) % 255), axis=-1).astype(np.uint8))


def test_input_aspect_fixed_per_photo_and_start_offset_has_camera_sign(photo):
    assert [aspect_for(i) for i in range(6)] == [(4, 3), (3, 4), (1, 1)] * 2
    reference = CameraRun(photo, aspect_for(0), "center", "follow").reference
    expected = [(0, 0), (-.16, 0), (.16, 0), (0, -.16), (0, .16)]
    for start, offset in zip(STARTS, expected, strict=True):
        camera = CameraRun(photo, aspect_for(0), start, "follow")
        event = camera.observe(result("hold"))
        assert event["reference_px"] == list(reference)
        assert event["offset"] == pytest.approx(offset, abs=.002)
        assert event["aligned"] == (start == "center")


def test_b08_same_pose_has_identical_jpeg_to_existing_b06_input(photo):
    row = {"id": 25, "author": "fixture"}
    _, _, aspect, _, dx, _, _ = next(camera_moves(row["id"]))
    meta, _, jpeg = next(photo_frames(row, photo, "dev"))
    camera = CameraRun(photo, aspect, "right" if dx > 0 else "left", "follow")
    assert camera.reference == tuple(meta["reference_px"])
    assert camera.jpeg() == jpeg


@pytest.mark.parametrize(("start", "back"), [("right", "left"), ("left", "right"), ("up", "down"), ("down", "up")])
def test_follow_reaches_and_affirms_target_with_two_explicit_holds(photo, start, back):
    camera = CameraRun(photo, (3, 4), start, "follow")
    first = camera.observe(result(back))
    second = camera.observe(result(back))
    center_jpeg = camera.jpeg()
    assert camera.observe(result("hold"))["aligned"] and not camera.done
    end = camera.observe(result("hold"))
    assert camera.done and camera.stop_reason == "two_holds"
    assert first["next_distance"] == second["distance"] < first["distance"]
    assert [e["aligned"] for e in camera.events] == [False, False, True, True]
    assert second["next_position"] == [0, 0]
    assert end["action"] == "none" and center_jpeg == camera.jpeg()
    with pytest.raises(RuntimeError):
        camera.observe(result("hold"))


def test_stay_ignores_movement_and_horizon_does_not_move_after_last_observation(photo):
    signals = ["left", "right", "up", "down", "left", "right"]
    for policy in ("follow", "stay"):
        camera = CameraRun(photo, (4, 3), "center", policy)
        for signal in signals:
            camera.observe(result(signal))
        assert camera.stop_reason == "budget" and len(camera.events) == 6
        assert camera.events[-1]["action"] == "none"
        assert sum(e["action"] != "none" for e in camera.events) == (5 if policy == "follow" else 0)
        if policy == "stay":
            assert all(e["aligned"] and e["next_aligned"] for e in camera.events)
        else:
            assert camera.events[0]["aligned"] and not camera.events[0]["next_aligned"]


def test_rejection_preserves_pose_and_consecutive_rejections_stop_regardless_of_reason(photo):
    camera = CameraRun(photo, (4, 3), "left", "follow")
    for signal in ("no_guidance", "hold", "no_guidance", "hold", "no_guidance"):
        camera.observe(result(signal))
        assert not camera.done
    camera.observe({"status": "no_guidance", "reason": "low_light"})
    assert camera.done and camera.stop_reason == "two_no_guidance"
    assert all(e["position"] == [-2, 0] and e["action"] == "none" for e in camera.events)


def test_boundaries_reject_whole_step_and_keep_same_pixels(photo):
    camera = CameraRun(photo, (4, 3), "right", "follow")
    assert camera.observe(result("right"))["next_position"] == [3, 0]
    last_valid_jpeg = camera.jpeg()
    blocked = camera.observe(result("right"))
    assert blocked["boundary_blocked"] and blocked["action"] == "none"
    assert blocked["position"] == blocked["next_position"] == [3, 0]
    assert blocked["distance"] == blocked["next_distance"]
    assert last_valid_jpeg == camera.jpeg()
    assert camera.observe(result("left"))["next_position"] == [2, 0]
