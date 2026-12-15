"""Per-frame selection among the valid boxes produced by the frozen UNIC model."""

from collections import Counter

import numpy as np

from . import simple_rule


CENTER_TOLERANCE = .055


def box_guidance(box):
    left, top, right, bottom = box
    dx = (left + right - 1) / 2
    dy = (top + bottom - 1) / 2
    if max(abs(dx), abs(dy)) <= CENTER_TOLERANCE:
        direction = "hold"
    elif abs(dx) >= abs(dy):
        direction = "right" if dx > 0 else "left"
    else:
        direction = "down" if dy > 0 else "up"
    return {"box": dict(left=left, top=top, right=right, bottom=bottom), "direction": direction}


def proposal_features(proposals):
    """One row per proposal, using only information available on the same service request."""
    boxes = np.asarray([box for box, _ in proposals], dtype=np.float64)
    scores = np.asarray([score for _, score in proposals], dtype=np.float64)
    centers = (boxes[:, :2] + boxes[:, 2:] - 1) / 2
    extent = boxes[:, 2:] - boxes[:, :2]
    overhang = np.maximum(0, -boxes[:, :2]) + np.maximum(0, boxes[:, 2:] - 1)
    ious = np.array([[simple_rule.box_iou(a, b) for b in boxes] for a in boxes])
    directions = np.array([box_guidance(box)["direction"] for box in boxes])
    votes = (directions[:, None] == directions[None, :]).mean(axis=1)
    typical = np.median(centers, axis=0)
    displacement = abs(centers)
    deviation = abs(centers - typical)
    return np.column_stack((
        scores, np.arange(len(boxes)) / 4,
        displacement.max(axis=1), displacement.min(axis=1), abs(centers[:, 0]),
        centers[:, 1], extent, overhang, extent.prod(axis=1),
        directions == "hold", votes, ious[:, 0], ious.mean(axis=1),
        deviation.max(axis=1), np.linalg.norm(centers - centers[0], axis=1),
        displacement.max(axis=1) * votes,
    ))


def select_index(proposals, selector="baseline", weights=None):
    """Choose an existing proposal; equal scores retain the author's ranking."""
    if not proposals:
        return None
    if selector == "baseline":
        return 0
    if selector == "stop_vote":
        directions = [box_guidance(box)["direction"] for box, _ in proposals]
        winner, votes = Counter(directions).most_common(1)[0]
        changes_stop_state = (directions[0] == "hold") != (winner == "hold")
        if changes_stop_state and votes >= 3 and 2 * votes > len(directions):
            return directions.index(winner)
        return 0
    if selector == "simple":
        return simple_rule.select_index(proposals)
    if selector != "learned":
        raise ValueError(f"Unknown UNIC proposal selector: {selector}")
    scores = proposal_features(proposals) @ weights["coefficients"]
    best = int(np.argmax(scores))
    return best if scores[best] - scores[0] > weights["margin"] else 0
