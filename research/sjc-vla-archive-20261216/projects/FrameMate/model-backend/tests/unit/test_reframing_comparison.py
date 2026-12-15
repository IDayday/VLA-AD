import pytest

from framing.simple_rule import box_iou, select_index
from training.reframing.compare import DIRECTIONS, classify, evaluate

BOXES = {k: (dx, dy, 1 + dx, 1 + dy) for k, (dx, dy) in {
    "left": (-.25, 0), "right": (.25, 0), "up": (0, -.25), "down": (0, .25), "hold": (0, 0)
}.items()}


def test_medoid_retains_original_indices_and_ties():
    assert select_index([]) is None
    a, b = BOXES["left"], BOXES["right"]
    assert select_index([(a, .9), (b, .7)]) == 0
    assert select_index([(a, .9), (b, .7), (b, .6)]) == 1
    assert box_iou(a, b) == pytest.approx(1 / 3)  # both boxes extend past the preview edge


def test_five_way_comparison_counts_every_frame_and_separates_scene_gate():
    rows = []
    for i, direction in enumerate(DIRECTIONS):
        wrong = "hold" if direction != "hold" else "up"
        proposals = [(BOXES[wrong], .8), (BOXES[direction], .6), (BOXES[direction], .5)]
        rows.append({
            "author": "creator", "photo": "source", "kind": "pan" if i < 4 else "settled",
            "step": i, "sequence": "1", "direction": direction, "box": BOXES[direction],
            "proposals": proposals, "scene_result": {"reason": "low_light"} if i == 0 else {"scene": "night"},
        })
    rows.append({**rows[-1], "step": 5, "proposals": []})
    audit = []
    report = evaluate(rows, paired_sink=audit.append)
    assert (report["photos"], report["authors"], report["frames"], report["sequences"]) == (1, 1, 6, 1)
    base, simple = report["methods"]["baseline"], report["methods"]["simple"]
    assert base["false_hold_rate"] == 1
    assert base["errors"] == {"false_hold": 4, "unnecessary_move": 1, "wrong_direction": 0, "no_proposal": 1}
    assert simple["false_hold_rate"] == 0
    assert simple["macro_recall"] == pytest.approx(.9)
    assert simple["mean_iou"] == pytest.approx(5 / 6)
    assert simple["service"] == {"visible": 4, "rejected": 2, "scene_rejected": 1,
                                  "composition_rejected_after_scene": 1, "visible_correct": 4,
                                  "errors": {"false_hold": 0, "wrong_direction": 0, "unnecessary_move": 0},
                                  "by_reason": {"low_light": 1, "low_confidence": 1}}
    assert base["service"]["errors"] == {"false_hold": 3, "wrong_direction": 0, "unnecessary_move": 1}
    assert report["candidate_upper_bound"]["macro_recall"] == simple["macro_recall"]
    assert report["by_kind"]["pan"]["methods"]["baseline"]["macro_recall"] is None
    assert report["pairs"]["baseline_to_simple"]["rescued"] == 5
    assert report["pairs"]["baseline_to_simple"]["lost"] == 0
    assert report["pairs"]["baseline_to_simple"]["photos_by_change_in_correct_frames"] == {
        "improved": 1, "tied": 0, "worse": 0}
    assert [r["methods"]["simple"]["index"] for r in audit] == [1] * 5 + [None]
    assert classify("left", "up") == "wrong_direction"


def test_each_original_casts_one_vote_regardless_of_frame_count():
    rows = []
    left, right = BOXES["left"], BOXES["right"]
    for photo, box, n in (("up", left, 3), ("down", right, 2), ("flat", right, 2)):
        proposals = [(right, .8), (left, .7), (left, .6)]
        if photo == "flat":
            proposals = proposals[:1]
        for step in range(n):
            rows.append(dict(photo=photo, author="a", sequence="pan", step=step, kind="pan",
                             direction="left" if box == left else "right", box=box,
                             scene_result={"scene": "night"}, proposals=proposals))
    counts = evaluate(rows)["pairs"]["baseline_to_simple"]
    assert counts["rescued"] == 3 and counts["lost"] == 2
    assert counts["photos_by_change_in_correct_frames"] == {"improved": 1, "tied": 1, "worse": 1}
