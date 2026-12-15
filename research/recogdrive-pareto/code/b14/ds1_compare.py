"""Same-token S0 comparisons. Resample complete acquisition sessions, never candidate trajectories."""

from pathlib import Path
import json, sys, os, csv, time
import numpy as np

out = Path("outputs/ds1")
root = Path("outputs/goal93")
keys = [
    "score",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
]
columns = ["PDMS", "NC", "DAC", "EP", "TTC", "C", "DDC"]
branches = ["P", "D0", "D1", "D2", "D3", "D4"]


def load(f):
    for i in range(6):
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):
            if i == 5:
                raise
            time.sleep(0.2 * (i + 1))


def save(f, x):
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(x, indent=1, allow_nan=False, ensure_ascii=False))
    tmp.replace(f)


def validate(data):
    assert (
        data.shape[1] == 7
        and data.min() >= -1e-8
        and data.max() <= 1.000001
        and np.isfinite(data).all()
    )
    s, nc, dac, ep, ttc, c, d = data.T
    assert np.max(abs(s - nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12)) < 1e-7
    return 100.0 * data
