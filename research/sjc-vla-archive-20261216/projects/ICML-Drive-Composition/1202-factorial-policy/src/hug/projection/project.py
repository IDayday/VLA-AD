"""Cubic residual controls at the same 2 Hz waypoints as the factorial panel."""
import os
from pathlib import Path
import sys
import numpy as np

CANONICAL = Path(__file__).resolve().parents[2] / "projection"
sys.path.insert(0, os.environ.get("HUG_PROJECTION_FROZEN", str(CANONICAL)))
from method import bank


def twist(scene):
    velocity = np.asarray(scene.ego_velocity, dtype=float)
    headings = np.asarray(scene.history[-2:,2], dtype=float)
    omega = np.arctan2(np.sin(headings[1]-headings[0]), np.cos(headings[1]-headings[0])) / 0.1
    return np.array([velocity[0], velocity[1], omega])


def submitted(il, rl, current_twist, arm):
    a, b = [np.asarray(x, dtype=float)[4:40:5] for x in (il, rl)]
    plan = bank(a,b,current_twist)[arm]
    return np.column_stack((-plan[:,1], plan[:,0]))
