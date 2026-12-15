import json
from pathlib import Path

import pytest

from framing.composition import select_guidance


EXAMPLES = json.loads(
    (Path(__file__).resolve().parents[3] / "doc/api/openapi-v1.json").read_text()
)["components"]["examples"]


def to_canvas(box, feature_hw):
    height, width = feature_hw
    px, py = round(width * .2), round(height * .2)
    return [
        (box["left"] * width + px) / (width + 2 * px),
        (box["top"] * height + py) / (height + 2 * py),
        (box["right"] * width + px) / (width + 2 * px),
        (box["bottom"] * height + py) / (height + 2 * py),
    ]


@pytest.mark.parametrize("feature_hw", [(27, 36), (36, 27), (27, 27), (27, 35)])
@pytest.mark.parametrize(
    "name", ["landscapeLeft", "portraitReady", "nightUp", "macroRight", "landscapeDown"]
)
def test_contract_boxes_across_aspects(feature_hw, name):
    expected = EXAMPLES[name]["value"]
    target = select_guidance([to_canvas(expected["box"], feature_hw)], [.5], feature_hw)
    assert target["box"] == pytest.approx(expected["box"])
    assert target["direction"] == expected["direction"]


def test_unpad_camera_extent_at_official_four_three_input():
    # 864 x 1152 pixels -> 27 x 36 visible cells, 37 x 50 expanded cells.
    full = select_guidance([[7 / 50, 5 / 37, 43 / 50, 32 / 37]], [.6], (27, 36))
    assert full["box"] == pytest.approx(dict(left=0, top=0, right=1, bottom=1))
    assert full["direction"] == "hold"


@pytest.mark.parametrize("bad", [
    [float("nan"), 0, 1, 1], [0, 0, float("inf"), 1], [0, .3, .5, .3],
    [.8, 0, .1, 1], [0, 0, .01, .01],
])
def test_bad_first_proposal_falls_back_to_valid_ranked_choice(bad):
    box = EXAMPLES["nightUp"]["value"]["box"]
    target = select_guidance([bad, to_canvas(box, (27, 36))], [.7, .6], (27, 36))
    assert target["direction"] == "up"


@pytest.mark.parametrize("score", [.01, float("nan")])
def test_unreliable_ranked_proposals_abstain(score):
    assert select_guidance([[.1, .1, .9, .9]], [score], (27, 36)) is None
