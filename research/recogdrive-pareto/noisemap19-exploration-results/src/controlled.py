"""A separate minimal two-lane world. Same downstream exit, explicit crossing permission.
No private data, trained models or claims about permission in real traffic.
"""
from itertools import product
import numpy as np
import csv, sys


def world(lead_gap, lead_v, rear_gap, rear_v, allowed, response, rng):
    # Both lanes continue toward same destination. A passive and a reacting car in the target lane.
    # Ego constant initial 10 m/s. Smooth ramp in acceleration over first second.
    t = np.arange(41)[None, :] / 10

    def request():
        move = (rng.random(16) < 0.04) & allowed
        return np.c_[move, rng.uniform(-2.2, 0.4, 16), rng.uniform(0, 0.8, 16)]

    grid = np.stack(
        [
            [allowed, a, d]
            for a, d in product([-1.0, -0.5, 0.0, 0.35], [0, 0.2, 0.4, 0.6])
        ]
    )
    p = np.vstack([request(), request(), grid])
    m, a, d = np.split(p, 3, axis=1)
    v = 10 + a * np.where(t < 1, t * t / 2, t - 0.5)
    x = 10 * t + a * np.where(t < 1, t**3 / 6, (t * t - t) / 2 + 1 / 6)
    u = np.clip((t - d) / 3.2, 0, 1)
    y = m * 3.6 * u**3 * (10 - 15 * u + 6 * u * u)
    # Rear car reacts 0.4 s after the signal. No reaction when no signal is issued.
    rear = -rear_gap + rear_v * t + 0.5 * response * m * np.maximum(t - d - 0.4, 0) ** 2
    front = lead_gap + lead_v * t
    adj = 33 + 10 * t
    # Box inflation longitudinal 4.8 + 1.2, lateral 1.9 + 0.3.
    gap0 = np.min(np.where(y < 2.2, front - x, 100), 1)
    gap1 = np.min(np.where(3.6 - y < 2.2, np.minimum(abs(x - rear), adj - x), 100), 1)
    comfort = (
        (abs(np.diff(y, n=2, axis=1) * 100).max(1) < 2.2)
        & (abs(np.diff(y, n=3, axis=1) * 1000).max(1) < 7)
        & (v.min(1) >= 0)
    )
    safe = (gap0 >= 6) & (gap1 >= 6) & comfort & ((m[:, 0] == 0) | allowed)
    # Distinguish front and back, even though most accepted merges are in front.
    label = np.where(y[:, -1] < 1, 0, np.where(x[:, -1] > rear[:, -1], 1, 2))
    score = x[:, -1] - 0.5 * np.ravel(a) ** 2
    ix = np.arange(48)
    old = safe & (ix < 16)
    known = np.isin(label, label[old])
    both = safe & known
    result = {}
    for arm, pick in [("B", (ix >= 16) & (ix < 32)), ("C", ix >= 32)]:
        unseen = pick & safe & ~known
        new = bool(
            old.any() and unseen.any() and score[unseen].max() >= score[both].max() + 2
        )
        result[arm + "_win"] = int(new)
        result[arm + "_dual"] = int(len(np.unique(label[(old | pick) & safe])) >= 2)
        result[arm + "_fails"] = int((pick & ~safe).sum())
        result[arm + "_front"] = int((pick & safe & (label == 1)).any())
        result[arm + "_back"] = int((pick & safe & (label == 2)).any())
    assert allowed or not (safe & (label != 0)).any()
    return result


def run():
    params = list(
        product([14, 18, 22, 26], [4, 5, 6, 7], [6, 10, 14, 18], [9, 11, 13, 15])
    )
    for allowed, acc in product([False, True], [-1.5, 0.0, 1.0]):
        rec = [
            world(*p, allowed, acc, np.random.default_rng(10240 + i))
            for i, p in enumerate(params)
        ]
        yield dict(
            permission=int(allowed),
            rear_accel=acc,
            settings=len(params),
            requests=48 * len(params),
            **{k: sum(r[k] for r in rec) for k in rec[0]}
        )


if __name__ == "__main__":
    rows = list(run())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
