"""R38 comfort probes. Official replay is the sole source of outcomes.

"peak" is the fitted trace's extremum in seconds, including t=0. A global
filter can peak at an endpoint even if a cause occurs well inside the path.
A proxy gradient only proposes a direction. No path is edited or scored by it.
"""
from functools import lru_cache
import numpy as np


SYMPTOMS = ("lon_acc", "lat_acc", "mag_jerk", "lon_jerk", "yaw_acc", "yaw_rate")
POS = (2.40, 4.89, 8.37, 4.13, 1.93, .95)
NEG = (4.05, *POS[1:])  # absolute limits on negative side


def _summarize(values, times, pos=POS, neg=NEG):
    """[N,6,T] -> per axis max signed-limit utilization. Equality fails."""
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 3 or values.shape[1:] != (6, len(times))
            or not np.isfinite(values).all()):
        raise ValueError("expected six finite traces per proposal")
    limit = np.where(values >= 0, np.asarray(pos)[:, None], np.asarray(neg)[:, None])
    ratio = np.abs(values) / limit
    k = ratio.argmax(axis=-1)
    at_peak = np.take_along_axis(values, k[..., None], axis=-1)[..., 0]
    return dict(severity=ratio.max(axis=-1), sign=np.where(at_peak < 0, -1., 1.),
                peak=np.asarray(times)[k])


def _traces(states, times, m):
    # Match the six metric functions in pdm_comfort_metrics. The implemented
    # yaw extractor has its own internal derivative window. Do not override it.
    n = len(times)
    return np.stack((
        m._extract_ego_acceleration(states, "x", window_length=n),
        m._extract_ego_acceleration(states, "y", window_length=n),
        m._extract_ego_jerk(states, "magnitude", times, window_length=n),
        m._extract_ego_jerk(states, "x", times, window_length=n),
        m._extract_ego_yaw_rate(states, times, deriv_order=2, poly_order=3, window_length=n),
        m._extract_ego_yaw_rate(states, times, window_length=n),
    ), axis=1)


def score_comfort(row, plans):
    """Call once in an initialized sim32 worker. Exclude the reference only.

    Returns scores [N,9], tracked boxes [N,40,5], and a dict of three [N,6]
    arrays in SYMPTOMS order. severity >= 1 marks failure of a component.
    """
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as m
    from feedback37 import rescore
    import sim32

    scores, tracked = rescore(row, plans)
    q = sim32.replay.tr.scorer
    times = np.arange(q.proposal_sampling.num_poses + 1, dtype=float) * q.proposal_sampling.interval_length
    pos = (m.max_lon_accel, m.max_abs_lat_accel, m.max_abs_mag_jerk, m.max_abs_lon_jerk,
           m.max_abs_yaw_accel, m.max_abs_yaw_rate)
    traces = _traces(q._states[1:], times, m)
    return scores, tracked, _summarize(traces, times, pos, (-m.min_lon_accel, *pos[1:]))


@lru_cache(maxsize=1)
def _matrices():
    """Map nine 2 Hz poses to 41 samples, then use the V1 linear filters."""
    from scipy.interpolate import CubicSpline
    from scipy.signal import savgol_filter

    knots = np.arange(9) * .5
    t = np.arange(41) * .1
    # Finite second differences at interior knots. Hold nearest estimate
    # beyond them. Cubic heading interpolation avoids spurious yaw-rate jumps.
    diff = np.diff(np.eye(9), n=2, axis=0) / .5**2
    accel = np.stack([np.interp(t, knots[1:-1], col) for col in diff.T], axis=1)
    angle = CubicSpline(knots, np.eye(9), axis=0)(t)
    def sg(window, derivative=0, order=2):
        return savgol_filter(np.eye(41), window, order, axis=0,
                             deriv=derivative, delta=.1)
    return (accel, angle, sg(41), sg(41, 1) @ sg(8),
            sg(5, 2, 3) @ angle, sg(5, 1) @ angle)


def proxy(plans, symptom, seconds, sign):
    """Differentiable signed utilization at fixed parent symptom, peak & sign.

    Input actor-local [N,8,3] plans, one integer 0..5, time in 0..4 seconds,
    and sign ±1 per row. Return [N]. Use the NEGATIVE noise gradient to reduce
    it. This approximates vehicle-frame acceleration via XY second differences
    projected along heading. It omits tracker dynamics and rounding. A change
    can improve the proxy while hurting the simulated peak or another metric.
    """
    import torch

    if plans.ndim != 3 or plans.shape[1:] != (8, 3) or not plans.is_floating_point():
        raise ValueError("need floating [N,8,3] decoded plans")
    def tensor(v, dtype=plans.dtype):
        return torch.as_tensor(v, device=plans.device, dtype=dtype).detach()
    n = len(plans)
    i = tensor(symptom, torch.long).expand(n)
    tick = (10 * tensor(seconds)).round().long().clamp(0, 40).expand(n)
    s = tensor(sign).expand(n)
    a, h, smooth, jerk, yaw_acc, yaw_rate = map(tensor, _matrices())
    pose = torch.cat((torch.zeros_like(plans[:, :1]), plans), dim=1)
    da = pose[:, 1:, 2] - pose[:, :-1, 2]
    unwrapped = torch.cat((pose[:, :1, 2], torch.atan2(da.sin(), da.cos()).cumsum(1)), dim=1)
    theta = unwrapped @ h.T
    ax, ay = (a @ pose[:, :, :2]).unbind(-1)
    lon = ax * theta.cos() + ay * theta.sin()
    lat = ay * theta.cos() - ax * theta.sin()
    mag = (ax.square() + ay.square() + 1.e-8).sqrt()
    traces = torch.stack((lon @ smooth.T, lat @ smooth.T, mag @ jerk.T, lon @ jerk.T,
                          unwrapped @ yaw_acc.T, unwrapped @ yaw_rate.T), dim=1)
    limit = torch.where(s < 0, tensor(NEG)[i], tensor(POS)[i])
    return s * traces[torch.arange(n, device=plans.device), i, tick] / limit
