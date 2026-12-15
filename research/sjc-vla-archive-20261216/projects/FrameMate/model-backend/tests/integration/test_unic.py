"""Real PPU and author weights, prepared by model-backend/prepare_ppu.sh."""

import numpy as np
import pytest
import torch
from PIL import Image

from framing.composition import ASSETS, CompositionModel


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available() or not (ASSETS / "checkpoint.pth").is_file():
        pytest.skip("Needs the DSW PPU and prepared UNIC weights")
    return CompositionModel()


def test_panning_left_recovers_aligned_view(model):
    # Two 60%-width windows on the same dog photograph. The rightmost window
    # cuts off its face at the left border. Pan left to bring the face into view.
    with Image.open(ASSETS / "sample.jpg") as image:
        w, h = image.size

        def window(center_x):
            bounds = ((center_x - .3) * w, .2 * h, (center_x + .3) * w, .8 * h)
            return np.asarray(image.crop(bounds).resize((480, 360)))

        right_window = window(.7)
        move = model(right_window)
        assert move["direction"] == "left"
        assert move["box"]["left"] < 0
        assert model(window(.3))["direction"] == "hold"
        repeat = model(right_window)
        assert repeat["direction"] == move["direction"]
        assert repeat["box"] == pytest.approx(move["box"], abs=1e-4)


def test_extreme_aspect_abstains_without_model_resizing(model):
    assert model(np.zeros((1, 1280, 3), dtype=np.uint8)) is None


@pytest.mark.parametrize("size", [(480, 360), (360, 480), (360, 360), (431, 377)])
def test_upload_coordinates_match_author_training_labels(model, size):
    # Compare production inversion against the independent forward map used to
    # label UNIC's training images, plus the actual feature shape on the PPU.
    from datasets.transforms import Normalize, resize
    from util.box_ops import box_cxcywh_to_xyxy
    from framing.composition import select_guidance

    width, height = size
    expected = [-.12, .14, .88, 1.06]
    target = {
        "boxes": torch.tensor([expected]) * torch.tensor([width, height, width, height]),
        "small_sign_in_all": torch.tensor([0., 0., 1., 1.]),
    }
    with Image.open(ASSETS / "sample.jpg") as source:
        image = source.resize(size)
    training_view, _, target = resize(image, image, target, 864)
    pixels = torch.zeros(3, training_view.height, training_view.width)
    _, _, target = Normalize([0.] * 3, [1.] * 3)(pixels, pixels, target)

    feature_shapes = []

    def record_shape(module, args, output):
        feature_shapes.append(tuple(output.shape[-2:]))

    hook = model.model.input_proj.register_forward_hook(record_shape)
    try:
        model(np.asarray(image))
    finally:
        hook.remove()
    assert feature_shapes == [(training_view.height // 32, training_view.width // 32)]
    boxes = box_cxcywh_to_xyxy(target["boxes"]).tolist()
    restored = select_guidance(boxes, [1.], feature_shapes[0])
    assert list(restored["box"].values()) == pytest.approx(expected, abs=1e-6)
    assert restored["direction"] == "left"
