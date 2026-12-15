"""Generate continuous, body-frame acceleration corrections to a fixed spatial VLA plan."""
import numpy as np


def controls(resolution=13):
    if resolution < 3 or resolution % 2 == 0:
        raise ValueError('The grid needs an odd number of settings including zero')
    axis = np.linspace(-1., 1., resolution)
    return np.stack(np.meshgrid(axis, axis, indexing='ij'), axis=-1).reshape(-1, 2)


def deform(command, coefficients, duration=4.):
    """A normalized pair adjusts forward and lateral acceleration over the whole command."""
    base = np.asarray(command, dtype=np.float64)
    u = np.asarray(coefficients, dtype=np.float64)
    if (base.shape not in ((40, 3), (8, 3)) or u.ndim != 2 or u.shape[1] != 2
            or not np.isfinite(base).all() or not np.isfinite(u).all() or np.abs(u).max() > 1.000001):
        raise ValueError('Expected one four-second ego trajectory and normalized finite controls')
    dt = duration / len(base)
    delta = np.diff(base[:, :2], axis=0, prepend=np.zeros((1, 2)))
    length = np.linalg.norm(delta, axis=1)
    direction = np.stack([np.cos(base[:, 2]), np.sin(base[:, 2])], axis=-1)
    np.divide(delta, length[:, None], out=direction, where=length[:, None] > 1e-9)
    midpoint_t = (np.arange(len(base)) + .5) * dt
    tau = .5
    ramp = -np.expm1(-midpoint_t / tau)
    integrated_ramp = midpoint_t - tau*ramp
    distance = np.maximum(0., length + 1.5 * u[:, :1] * integrated_ramp * dt)
    # The floor in speed softens lateral authority near a stop. The native
    # controller subsequently tracks the complete perturbed command.
    curvature = (.90 * u[:, 1:] * ramp) / (np.square(distance/dt) + 2.**2)
    d_heading = curvature * distance
    endpoint_heading = np.cumsum(d_heading, axis=1)
    midpoint_heading = endpoint_heading - .5*d_heading
    x, y = direction.T
    cs, sn = np.cos(midpoint_heading), np.sin(midpoint_heading)
    increments = np.stack([x*cs - y*sn, x*sn + y*cs], axis=-1) * distance[:, :, None]
    result = np.empty((len(u), len(base), 3), dtype=np.float64)
    result[:, :, :2] = increments.cumsum(axis=1)
    angle = base[:, 2] + endpoint_heading
    result[:, :, 2] = np.arctan2(np.sin(angle), np.cos(angle))
    result[np.all(u == 0., axis=1)] = base
    return result
