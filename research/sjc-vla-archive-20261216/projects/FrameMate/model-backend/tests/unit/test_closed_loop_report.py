import pytest
from PIL import Image

from training.reframing.closed_loop import CameraRun
from training.reframing.closed_loop_report import score_report, score_sequence


def trace(start, arm, signals, photo=7):
    camera = CameraRun(Image.new("RGB", (1000, 750)), (4, 3), start, arm)
    for signal in signals:
        response = ({"status": "no_guidance", "reason": "no_subject"} if signal == "no_guidance"
                    else {"status": "ok", "direction": signal})
        event = camera.observe(response)
        event.update(response=response, elapsed_ms=100.0, http_status=200, jpeg_sha256=str(camera.reference) + str(event["view_px"]))
    assert camera.done
    return score_sequence(dict(photo=photo, author="author", model="B04", start=start, aspect="4:3",
                               policy=arm, events=camera.events, stop_reason=camera.stop_reason))


def test_signals_and_executed_moves_use_different_denominators():
    follow = trace("left", "follow", ["right", "right", "hold", "hold"])
    stay = trace("left", "stay", ["right", "right", "hold", "hold"])
    report = score_report([follow, stay])
    assert report["paired_starts"] == 1
    assert report["http_frames"] == 8
    assert report["actual_moves"] == 2
    assert follow["first_reach_step"] == 2
    assert follow["moves_to_first_reach"] == 2
    assert follow["counts"]["effective_offset_moves"] == 2
    assert follow["flags"]["two_aligned_holds"]
    assert stay["counts"]["false_hold_frames"] == 2
    assert stay["counts"]["toward_suggestions"] == 2
    assert stay["flags"]["ended_false_two_holds"]
    assert not stay["flags"]["reached"]
    pair = report["comparisons"]["B04/stay_to_follow"]["offset"]["outcomes"]["two_aligned_holds"]
    assert pair == dict(both=0, after_only=1, before_only=0, neither=0)
    assert report["per_photo"]["7"]["arms"]["B04/follow"]["rtt_ms"]["n"] == 4


def test_departures_regaining_alignment_and_refusals():
    follow = trace("center", "follow", ["left", "right", "no_guidance", "no_guidance"])
    assert follow["flags"]["reached"] and follow["flags"]["final_two_aligned"]
    assert not follow["flags"]["confirmed_kept"]
    assert follow["counts"]["left_alignment_events"] == 1
    assert follow["counts"]["farther_steps"] == 1
    assert not follow["flags"]["ended_farther"]
    assert follow["rejections"] == {"no_subject": 2}
    stay = trace("center", "stay", ["left", "right", "no_guidance", "no_guidance"])
    assert stay["counts"]["aligned_move_suggestions"] == 2
    assert stay["counts"]["left_alignment_events"] == 0
    assert stay["flags"]["confirmed_kept_with_rejection"]
    assert not stay["flags"]["two_aligned_holds"]


def test_lateral_and_reverse_are_distinct_from_effective_correction():
    row = trace("left", "follow", ["down", "left", "no_guidance", "no_guidance"])
    assert row["counts"]["lateral_moves"] == 1
    assert row["counts"]["reverse_moves"] == 1
    assert row["counts"]["effective_offset_moves"] == 0
    assert row["counts"]["farther_steps"] == 2 and row["flags"]["ended_farther"]


def test_terminal_observation_can_reach_without_confirming_settling():
    row = trace("left", "follow", ["right", "down", "up", "hold", "right", "hold"])
    assert row["first_reach_step"] == 5
    assert row["flags"]["kept_from_first"]
    assert not row["flags"]["confirmed_kept"]


def test_incomplete_pairs_duplicates_and_mismatched_frames_are_rejected():
    follow = trace("center", "follow", ["hold", "hold"])
    stay = trace("center", "stay", ["hold", "hold"])
    with pytest.raises(ValueError, match="both follow and stay"):
        score_report([follow])
    with pytest.raises(ValueError, match="Duplicate start"):
        score_report([follow, stay, stay])
    with pytest.raises(ValueError, match="starting JPEG"):
        score_report([follow, dict(stay, _initial=("different", [], []))])
    with pytest.raises(ValueError, match="five starts"):
        score_report([follow, stay], manifest=[{"id": 7}])
