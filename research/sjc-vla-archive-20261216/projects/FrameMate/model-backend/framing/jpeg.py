"""Validate the compressed frame before allocating its pixel buffer."""

import re

import cv2
import numpy as np

MAX_BYTES = 524_288
MAX_EDGE = 1280
# An entropy scan can contain stuffed FF bytes and restart markers. All other
# markers end the scan, including metadata between scans of a progressive JPEG.
END_OF_SCAN = re.compile(rb"\xff([^\x00\xff\xd0-\xd7])")
SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


class FrameError(ValueError):
    def __init__(self, status: int = 400, code: str = "invalid_jpeg"):
        self.status = status
        self.code = code
        super().__init__(code)


def validate_jpeg(data: bytearray) -> None:
    if len(data) > MAX_BYTES:
        raise FrameError(413, "frame_too_large")
    if not data.startswith(b"\xff\xd8"):
        raise FrameError()
    pos = 2
    has_size = False
    has_scan = False
    while pos + 1 < len(data):
        if data[pos] != 0xFF:
            raise FrameError()
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            raise FrameError()
        marker = data[pos]
        pos += 1
        if marker == 0xD9 and has_scan and pos == len(data):
            return
        if marker in (0, 1, 0xE1, 0xED, 0xFE) or 0xD0 <= marker <= 0xD9:
            raise FrameError()
        length = int.from_bytes(data[pos:pos + 2], "big")
        end = pos + length
        if length < 2 or end > len(data):
            raise FrameError()
        if marker in SOF:
            if has_size or length < 8:
                raise FrameError()
            height = int.from_bytes(data[pos + 3:pos + 5], "big")
            width = int.from_bytes(data[pos + 5:pos + 7], "big")
            if max(width, height) > MAX_EDGE:
                raise FrameError(413, "frame_too_large")
            if not width or not height:
                raise FrameError()
            has_size = True
        pos = end
        if marker == 0xDA:
            if not has_size:
                raise FrameError()
            has_scan = True
            marker_match = END_OF_SCAN.search(data, pos)
            if marker_match is None:
                raise FrameError()
            pos = marker_match.start()
    raise FrameError()


def decode_rgb(data: bytearray) -> np.ndarray:
    validate_jpeg(data)
    try:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise FrameError()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except cv2.error:
        raise FrameError() from None
