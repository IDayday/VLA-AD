import numpy as np


def tracked_local(states):
    p = states[1:, :, :3]
    assert p.shape == (16, 41, 3)
    x, y, heading = p[0, 0]
    cs, sn = np.cos(heading), np.sin(heading)
    a = (p[:, :, 2:3] - heading + np.pi) % (2 * np.pi) - np.pi
    xy = (p[:, :, :2] - [x, y]) @ np.array([[cs, -sn], [sn, cs]])
    return np.concatenate([xy, a], -1)[:, 5::5]
