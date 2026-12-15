"""Find candidate readouts of a single driving head on the static TRAIN objective."""
import math

import numpy as np
from scipy.optimize import minimize
import torch

from smooth_choice_solve import Preference


def motion(aux, flat):
    """Float64 embedding and its piecewise analytic Jacobian with respect to 16 logits."""
    u = np.asarray(flat, dtype=np.float64).reshape(8, 2)
    t = np.arange(1, 9)
    tanh = np.tanh(u)
    speed0 = np.clip(float(aux[16]), 0., 35.)
    previous = np.clip(-2. * float(aux[8]) / (speed0 + 1.), -.18, .18)
    raw_speed = speed0 + 3. * tanh[:, 0].cumsum()
    speed = np.clip(raw_speed, 0., 38.)
    speed_grad = np.zeros((8, 16))
    speed_grad[:, ::2] = np.tril(np.ones((8, 8))) * (3. * (1. - tanh[:, 0]**2))
    speed_grad *= ((raw_speed > 0.) & (raw_speed < 38.))[:, None]
    length = .25 * (speed + np.r_[speed0, speed[:-1]])
    length_grad = .25 * (speed_grad + np.vstack((np.zeros(16), speed_grad[:-1])))
    curvature = .26 * tanh[:, 1] + previous * np.exp(-t / 2.)
    curve_grad = np.zeros((8, 16))
    curve_grad[t - 1, 2 * t - 1] = .26 * (1. - tanh[:, 1]**2)
    raw_turn = curvature * length
    turn = np.clip(raw_turn, -.8, .8)
    turn_grad = (curve_grad * length[:, None] + length_grad * curvature[:, None])
    turn_grad *= (np.abs(raw_turn) < .8)[:, None]
    yaw, yaw_grad = turn.cumsum(), turn_grad.cumsum(0)
    mid, mid_grad = yaw - .5 * turn, yaw_grad - .5 * turn_grad
    sine, cosine = np.sin(mid), np.cos(mid)
    x, y = np.cumsum(length * cosine), np.cumsum(length * sine)
    x_grad = (length_grad * cosine[:, None] - mid_grad * (length * sine)[:, None]).cumsum(0)
    y_grad = (length_grad * sine[:, None] + mid_grad * (length * cosine)[:, None]).cumsum(0)
    base = np.stack((x / 5., y / 2., 1.5 * np.sin(yaw), 1.5 * (np.cos(yaw) - 1.)), axis=1)
    jac = np.stack((x_grad / 5., y_grad / 2., 1.5 * yaw_grad * np.cos(yaw)[:, None],
                    -1.5 * yaw_grad * np.sin(yaw)[:, None]), axis=1)
    return base.reshape(32) / math.sqrt(8.), jac.reshape(32, 16) / math.sqrt(8.)


def search(aux, starts, criterion):
    def fun(flat):
        point, jac = motion(aux, flat)
        value, gradient = criterion(point)
        return value, gradient @ jac
    best = None
    count = 0
    for start in starts:
        x0 = np.clip(np.asarray(start, dtype=np.float64).reshape(16), -5., 5.)
        solution = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=[(-5., 5.)] * 16,
                            options={'maxiter':80, 'ftol':1e-11, 'gtol':1e-7, 'maxls':30})
        count += int(solution.nit)
        for point in (x0, solution.x):
            value, _ = fun(point)
            if np.isfinite(value) and (best is None or value < best[0]):
                best = float(value), np.ascontiguousarray(point.reshape(8, 2))
    if best is None:
        raise ValueError('No finite optimizer start or trajectory')
    return best[1], count


def loss_candidates(aux, original, points, q, kind, hard):
    model = Preference(points, q, np.asarray(hard, dtype=int), kind)
    starts = [original] + [np.tile(value, (8, 1)) for value in
                           ((0., 0.), (.35, 0.), (-.35, 0.), (0., .35), (0., -.35))]
    # Replay the best point from every start. The floating-point head can perturb its ordering.
    return [search(aux, [start], model.evaluate) for start in starts]


def high_candidates(aux, original, base_point, points, q, ids):
    high = np.flatnonzero(q >= np.max(q) - .05)
    distance = np.sum((points[high] - base_point)**2, axis=1)
    order = high[np.lexsort((np.asarray(ids)[high], distance))]
    top = np.flatnonzero(q == q.max())
    target = list(dict.fromkeys([*order[:3], order[-1], top[np.argmin(np.asarray(ids)[top])]]))
    results = []
    for index in target:
        def distance_to_site(point):
            delta = point - points[index]
            return .5 * delta @ delta, delta
        for start in (original, np.zeros((8, 2))):
            logits, count = search(aux, [start], distance_to_site)
            results.append((int(index), logits, count))
    return results


def readout_inputs(actor, observation):
    layer = actor.control[-1][-1]
    cache = {}
    def capture(_, inputs):
        cache['hidden'] = inputs[0].detach().numpy().copy()[0]
    hook = layer.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            original_poses = actor(*observation).numpy()[0].copy()
    finally:
        hook.remove()
    hidden = cache['hidden']
    matrix = np.column_stack((hidden.astype(np.float64), np.ones(8)))
    right_inverse = np.linalg.pinv(matrix)
    eigenvalues = np.linalg.svd(matrix, compute_uv=False)
    residual = float(np.linalg.norm(np.eye(8) - matrix @ right_inverse, np.inf))
    with torch.inference_mode():
        original = layer(torch.from_numpy(hidden)).numpy().copy()
    return original_poses, original, right_inverse, residual, eigenvalues


def readout_for(right_inverse, logits):
    affine = (right_inverse @ logits).T.astype(np.float32)
    return affine[:, :-1].copy(), affine[:, -1].copy()


def replay(actor, observation, weight, bias):
    layer = actor.control[-1][-1]
    with torch.inference_mode():
        layer.weight.copy_(torch.tensor(weight))
        layer.bias.copy_(torch.tensor(bias))
        return actor(*observation).numpy()[0].copy()
