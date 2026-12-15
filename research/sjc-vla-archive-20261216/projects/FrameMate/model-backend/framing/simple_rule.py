"""Choose the UNIC box most consistent with the other proposals for this frame."""

import math


def box_iou(a, b):
    """Intersection over union in the unbounded coordinate system of the uploaded JPEG."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area_a + area_b - w * h)


def select_index(proposals):
    if not proposals:
        return None
    # The sum includes self-IoU (one for every box). Ties retain UNIC's ranking.
    boxes = [box for box, _ in proposals]
    return max(range(len(boxes)), key=lambda i: math.fsum(box_iou(boxes[i], other) for other in boxes))
