"""Vectorize exact V2 reference pose interpolation and simulate trajectories in independent rows."""

from base26 import SNAP
import sys, time
import numpy as np
import base26 as b
import pickle

sys.path.insert(0, str(SNAP / "gridpilot18"))
import replay as rp
import navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics as cm
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.actor_state.state_representation import TimePoint, TimeDuration
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array as vector,
)
from scipy.spatial.distance import cdist

RMS = np.array([getattr(cm, k + "_threshold") for k in ("acceleration", "jerk", "yaw_rate", "yaw_accel")])


def reference(p, start, us):
    n = len(p)
    orig = start[:, :3]
    s = us[:, None] * 1.0e-6
    timeline = np.empty((n, 9), "i8")
    timeline[:, 0] = us
    timeline[:, 1:] = ((np.arange(1, 9) * 0.5 + s) * 1e6).astype("i8")
    x = ((np.arange(41) * 0.1 + s) * 1e6).astype("i8").clip(us[:, None], timeline[:, -1:])
    idx = np.tile(np.maximum(0, np.arange(41) - 1) // 5, (n, 1))
    j = np.arange(n)[:, None]
    idx = np.where((idx > 0) & (x < timeline[j, idx]), idx - 1, idx)
    idx = np.where((idx < 7) & (x > timeline[j, idx + 1]), idx + 1, idx)
    lo = timeline[j, idx]
    hi = timeline[j, idx + 1]
    assert ((lo <= x) & (hi >= x)).all()
    theta = orig[:, 2]
    rot = np.zeros((n, 1, 3, 3))
    rot[:, 0, 0, 0] = rot[:, 0, 1, 1] = np.cos(theta)
    rot[:, 0, 1, 0] = np.sin(theta)
    rot[:, 0, 0, 1] = -np.sin(theta)
    rot[:, 0, :2, 2] = orig[:, :2]
    rot[:, 0, 2, 2] = 1
    obj = np.zeros((n, 8, 3, 3))
    h = p[:, :, 2].astype("f8")
    obj[:, :, 0, 0] = obj[:, :, 1, 1] = np.cos(h)
    obj[:, :, 1, 0] = np.sin(h)
    obj[:, :, 0, 1] = -obj[:, :, 1, 0]
    obj[:, :, :2, 2] = p[:, :, :2]
    obj[:, :, 2, 2] = 1
    global_matrix = rot @ obj
    a = np.empty((n, 9, 3), float)
    a[:, 0] = orig
    a[:, 1:, :2] = global_matrix[:, :, :2, 2]
    a[:, 1:, 2] = np.arctan2(global_matrix[:, :, 1, 0], global_matrix[:, :, 0, 0])
    a[:, :, 2] = np.unwrap(a[:, :, 2], axis=1)
    f = a[j, idx]
    g = a[j, idx + 1]
    out = np.zeros((n, 41, 11), float)
    out[:, :, :3] = f + (g - f) / (hi - lo)[:, :, None] * (x - lo)[:, :, None]
    out[:, :, 2] = (out[:, :, 2] + np.pi) % (2 * np.pi) - np.pi
    out[:, :6, 3:8] = (
        start[:, None, 3:8]
        - start[:, None, 3:8] / (timeline[:, 1] - us)[:, None, None] * (x[:, :6] - us[:, None])[:, :, None]
    )
    return out


def simulate(p, init, us):
    inputs = reference(p, init, us)
    sim = rp.v.sim
    sim._motion_model._vehicle = get_pacifica_parameters()
    sim._tracker._discretization_time = 0.1
    sim._tracker.update(inputs)
    out = np.zeros_like(inputs)
    out[:, 0] = init
    iterations = [SimulationIteration(TimePoint(k * 100000), k) for k in range(41)]
    step = TimeDuration.from_s(0.1)
    for k in range(40):
        cmd = sim._tracker.track_trajectory(iterations[k], iterations[k + 1], out[:, k])
        out[:, k + 1] = sim._motion_model.propagate_state(
            states=out[:, k], command_states=cmd, sampling_time=step
        )
    return out


def features(z):
    g = cm.extract_features(z, np.arange(36) * 0.1)
    return (
        np.stack([g[k] for k in ["acceleration", "jerk", "yaw_rate", "yaw_accel"]], axis=1)
        / RMS[None, :, None]
    )


def edge(z1, z2):
    start = features(z1[:, 5:])
    end = features(z2[:, :-5])
    e = np.ones((len(z1), len(z2)), bool)
    for k in range(4):
        d = cdist(start[:, k], end[:, k], "sqeuclidean")
        e &= d <= 36
    return e


if __name__ == "__main__":
    rp.init()
    b.common()
    for i in [0, 12, 1024, 80465]:
        c = pickle.loads(rp.raw(b.rows[i]))
        p = b.plan[b.off[i] : b.off[i + 1]]
        init = np.tile(vector(c.ego_state), (len(p), 1))
        us = np.full(len(p), c.ego_state.time_us)
        a = reference(p, init, us)
        z = rp.sim(c, p)
        print(
            i,
            len(p),
            np.max(abs(rp.array(c, p, rp.v.steps) - a)),
            np.max(abs(z - simulate(p, init, us))),
            flush=True,
        )
    for n in [200, 500, 1000, 2000]:
        t = time.time()
        j = np.arange(n) % len(p)
        z = simulate(p[j], init[j], us[j])
        u = time.time()
        features(z[:, :-5])
        features(z[:, 5:])
        print(n, u - t, time.time() - u, flush=True)
