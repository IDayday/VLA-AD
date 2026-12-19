"""Derive conditional progress with no independence assumption or extra optimization."""
import numpy as np


def choose(pred, pi):
    assert pred.shape[:-1] == pi.shape and pi.shape[-1] == 8
    f = pred[..., 1]
    assert np.all((f >= 0) & (f <= 1))
    ix = np.argmax(pi, axis=-1)
    floor = np.take_along_axis(f, ix[..., None], -1)
    expected = np.clip((12 * pred[..., 0] - 7 * f) / 5.0, 0.0, f)
    target = np.where(f >= floor, expected, -np.inf)
    choice = np.where(target == target.max(-1, keepdims=True), pi, -1.0).argmax(-1)
    assert np.all(np.take_along_axis(f, choice[..., None], axis=-1) >= floor)
    return choice
