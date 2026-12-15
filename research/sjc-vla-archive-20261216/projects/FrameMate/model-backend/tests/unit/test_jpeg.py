import io

import numpy as np
import pytest
from PIL import Image

from framing.jpeg import FrameError, decode_rgb


def jpeg(size=(16, 12), **kwargs):
    stream = io.BytesIO()
    Image.new("RGB", size, (220, 40, 5)).save(stream, format="JPEG", **kwargs)
    return stream.getvalue()


@pytest.mark.parametrize("progressive", [True, False])
def test_rgb_and_scan_formats(progressive):
    rgb = decode_rgb(jpeg(progressive=progressive))
    assert rgb.shape == (12, 16, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_allclose(rgb[0, 0], [220, 40, 5], atol=2)


@pytest.mark.parametrize("marker", [0xE1, 0xED, 0xFE])
@pytest.mark.parametrize("offset", [2, -2])
def test_restricted_metadata_before_or_after_scan(marker, offset):
    body = jpeg()
    tagged = body[:offset] + bytes([255, marker, 0, 3, 65]) + body[offset:]
    with pytest.raises(FrameError, match="invalid_jpeg"):
        decode_rgb(tagged)


@pytest.mark.parametrize("body", [b"", b"PNG", jpeg()[:-2], jpeg() + jpeg(),
                                  b"\xff\xd8\xff\xe0\xff\xff"])
def test_invalid_image(body):
    with pytest.raises(FrameError, match="invalid_jpeg"):
        decode_rgb(body)


def test_edge_limit_checked_before_decode(monkeypatch):
    def unexpected_decode(*args):
        pytest.fail("oversized image reached decoder")

    monkeypatch.setattr("framing.jpeg.cv2.imdecode", unexpected_decode)
    with pytest.raises(FrameError, match="frame_too_large"):
        decode_rgb(jpeg((4, 1281)))
