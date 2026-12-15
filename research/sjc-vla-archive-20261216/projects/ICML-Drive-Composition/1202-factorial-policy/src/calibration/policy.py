"""Distance- and slope-preserving horizon calibration for one current plan."""

import numpy as np


DT = 0.5
KNOTS = 8
TIME_INDEX = np.arange(1, KNOTS + 1, dtype=float)
CONSTRAINT = np.stack((np.ones(KNOTS), TIME_INDEX))
NULL = np.linalg.svd(CONSTRAINT, full_matrices=True)[2][2:].T


def step_speeds(plan):
    plan = np.asarray(plan, dtype=np.float64)
    if plan.shape[-2:] != (KNOTS, 3) or not np.isfinite(plan).all():
        raise ValueError("Expected finite four-second XY-yaw plans at 2 Hz")
    xy = plan[..., :2]
    origin = np.zeros((*xy.shape[:-2], 1, 2), dtype=np.float64)
    differences = np.diff(np.concatenate((origin, xy), axis=-2), axis=-2)
    return np.linalg.norm(differences, axis=-1) / DT


def solve(design, observed):
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, observed, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Calibration design is rank deficient")
    return coefficients, {"rank": int(rank), "condition_number": float(singular_values[0] / singular_values[-1])}


def interval_weights(gaps_seconds):
    gap = np.asarray(gaps_seconds)[:, None, None]
    current = gap + np.arange(KNOTS - 1)[None, :, None] * DT
    past = np.arange(KNOTS)[None, None, :] * DT
    overlap = np.maximum(0, np.minimum(current + DT, past + DT) - np.maximum(current, past))
    return overlap / overlap.sum(axis=-1, keepdims=True)


def fit_coefficients(speeds, current, previous, prior_weights=None):
    speed = np.asarray(speeds, dtype=np.float64)
    now, past = speed[current], speed[previous]
    z_now, z_past = now.mean(1), past.mean(1)
    if prior_weights is None:
        past_overlap = past[:, 1:]
        past_basis = NULL[1:]
    else:
        past_overlap = np.einsum("pij,pj->pi", prior_weights, past)
        past_basis = prior_weights @ NULL
    samples = (now[:, :-1] - past_overlap).ravel()
    basis_size = NULL.shape[1]
    constant = np.broadcast_to(NULL[:-1] - past_basis, (len(now), KNOTS - 1, basis_size))
    conditional = z_now[:, None, None] * NULL[:-1] - z_past[:, None, None] * past_basis
    paired_design = np.concatenate((constant, conditional), axis=2).reshape(-1, 2 * basis_size)
    params, paired_fit = solve(paired_design, samples)
    fixed, constant_fit = solve(constant.reshape(-1, basis_size), samples)
    design = np.column_stack((np.ones(len(speed)), speed.mean(1)))
    # Multiplication by NULL removes each trajectory's own level and linear trend.
    unpaired, unpaired_fit = solve(design, speed @ NULL)
    paired = np.stack((NULL @ params[:basis_size], NULL @ params[basis_size:]))
    result = {"phase": paired, "constant": np.stack((NULL @ fixed, np.zeros(KNOTS))),
              "unpaired": unpaired @ NULL.T, "reverse": paired[:, ::-1].copy()}
    return result, {"phase": paired_fit, "constant": constant_fit, "unpaired": unpaired_fit}


def corrected_speeds(speeds, coefficients):
    speeds = np.asarray(speeds, dtype=np.float64)
    intercept, slope = np.asarray(coefficients, dtype=np.float64)
    proposal = -intercept - speeds.mean(axis=-1, keepdims=True) * slope
    bound = np.full_like(proposal, np.inf)
    np.divide(speeds, -proposal, out=bound, where=proposal < 0)
    gain = np.minimum(1, np.min(bound, axis=-1))
    adjusted = speeds + gain[..., None] * proposal
    if np.min(adjusted) < -1e-10 or not np.allclose(adjusted @ CONSTRAINT.T, speeds @ CONSTRAINT.T,
                                                   atol=1e-9, rtol=0):
        raise ValueError("Calibration changed the speed level/trend or produced a negative step")
    return np.maximum(adjusted, 0), gain


def retime_plan(plan, coefficients):
    from operators import compose

    plan = np.asarray(plan, dtype=np.float64)
    speeds = step_speeds(plan)
    adjusted, gain = corrected_speeds(speeds, coefficients)
    if np.array_equal(adjusted, speeds):
        return plan.copy(), float(gain)
    distance = np.cumsum(adjusted) * DT
    total = speeds.sum() * DT
    proxy = np.zeros_like(plan)
    proxy[:, 0] = np.minimum(distance, total)
    proxy[-1, 0] = total
    result = compose(plan, proxy)
    result[-1] = plan[-1]
    return result, float(gain)
