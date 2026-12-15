"""Small alignment classifier on frozen UNIC proposals and an oriented detail map."""

import cv2
import numpy as np


def alignment_features(proposals, rgb, grid):
    # Rotate the two axes into the top proposal's suggested movement direction.
    # Left/right, and up/down, then provide examples of the same decision.
    boxes = np.array([box for box, score in proposals])
    scores = np.array([score for box, score in proposals])
    centers = (boxes[:, :2] + boxes[:, 2:] - 1) / 2
    axis = int(abs(centers[0, 1]) > abs(centers[0, 0]))
    sign = 1 if centers[0, axis] >= 0 else -1
    along = sign * centers[:, axis]
    across = abs(centers[:, 1 - axis])
    extent = boxes[:, 2:] - boxes[:, :2]
    offset = np.maximum(abs(along), across)

    small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Local contrast measures how much detail would be cut by a pan in either
    # direction. Summaries are computed in the same orientation as the boxes.
    detail = np.mean(abs(small - cv2.GaussianBlur(small, (0, 0), 3)), axis=2)
    profile = detail.mean(axis=axis)
    if sign < 0:
        profile = profile[::-1]
    profile = profile / (profile.mean() + 1e-6)
    near_edge = profile[-12:].mean()
    far_edge = profile[:12].mean()
    hand = np.array([
        along[0], across[0], along.mean(), across.mean(), along.min(), along.max(),
        offset.min(), offset.max(), along.std(), across.std(),
        extent[0, axis], extent[0, 1 - axis], scores[0], scores[0] - scores[-1],
        near_edge, far_edge, profile[24:40].mean(),
        profile @ np.linspace(-1, 1, len(profile)) / len(profile),
        axis, sign, float(np.mean(offset <= .055)), float(np.mean(along > 0)),
    ], dtype=np.float64)
    # Compare incoming / outgoing edges of the visible image on UNIC's frozen
    # encoder map. Preserve vertical sign because sky/ground have distinct roles.
    strips = grid.mean(axis=1 if axis == 0 else 2)
    if sign < 0:
        strips = strips[:, ::-1]
    return np.concatenate((hand, strips[:, 2] - strips[:, 0],
                           strips[:, 1] - (strips[:, 2] + strips[:, 0]) / 2))


def centered_offset(box):
    return max(abs((box[0] + box[2] - 1) / 2), abs((box[1] + box[3] - 1) / 2))


def aligned_box(proposals, rgb, grid, weights, center_tolerance):
    box = proposals[0][0]
    dx, dy = (box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2
    # Keep strong directional requests; the alignment head resolves small pans.
    if not center_tolerance < centered_offset(box) <= weights["max_shift"]:
        return box
    features = alignment_features(proposals, rgb, grid)
    logit = np.dot(features, weights["coefficients"]) + weights["bias"]
    if logit < weights["threshold"]:
        return box
    for candidate, _ in proposals[1:]:
        if centered_offset(candidate) <= center_tolerance:
            return candidate
    # Keep UNIC's recommended extents and remove only the small center offset.
    return (box[0] - dx, box[1] - dy, box[2] - dx, box[3] - dy)
