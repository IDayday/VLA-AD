"""Select two simulator calls using only frozen pre-feedback features."""

from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog


def probabilities(cost):
    cost = np.maximum(cost, 1e-6)
    return 0.25 / cost.shape[-1] + 0.75 * cost / cost.sum(axis=-1, keepdims=True)


def minimum_matching(cost):
    n, m, _ = cost.shape
    if m <= 4:
        options = np.asarray(list(permutations(range(m))))
        losses = cost[:, np.arange(m)[None, :], options].sum(axis=-1)
        return options[losses.argmin(axis=1)]
    out = np.empty((n,m), dtype=np.int32)
    for k, matrix in enumerate(cost):
        _, out[k] = linear_sum_assignment(matrix)
    return out


def order_matching(a, b):
    left = np.argsort(a, axis=-1, kind="stable")
    right = np.argsort(b, axis=-1, kind="stable")
    result = np.empty_like(left)
    np.put_along_axis(result, left, right, axis=-1)
    return result


def match_distribution(permutation, weight=None):
    n, m = permutation.shape
    matrix = np.zeros((n,m,m))
    matrix[np.arange(n)[:,None], np.arange(m)[None,:], permutation] = (
        np.full((n,m), 1/m) if weight is None else weight)
    return matrix


def on_edges(matrix, permutation):
    return np.take_along_axis(matrix, permutation[...,None], axis=-1)[...,0]


@lru_cache
def transport_equations(m):
    row_sums = np.repeat(np.eye(m), m, axis=1)
    col_sums = np.tile(np.eye(m), (1,m))
    return np.concatenate((row_sums, col_sums[:-1]))


@lru_cache
def small_transport_bases(m):
    # An extreme point on a 3x3 transportation polytope uses at most five edges.
    # Enumerating the fixed bases amortizes thousands of tiny transport programs.
    from itertools import combinations
    a = transport_equations(m)
    bases, inverses = [], []
    for columns in combinations(range(m*m), 2*m-1):
        square = a[:,columns]
        if np.linalg.matrix_rank(square) == 2*m-1:
            bases.append(columns)
            inverses.append(np.linalg.inv(square))
    return np.asarray(bases), np.asarray(inverses)


def transport_with_margins(cost, left, right):
    n, m, _ = cost.shape
    target = np.concatenate((left, right[:,:-1]), axis=1)
    plan = np.zeros((n,m*m))
    if m <= 3:
        bases, inverses = small_transport_bases(m)
        flows = np.einsum("bij,nj->nbi", inverses, target)
        objectives = (flows * cost.reshape(n,-1)[:,bases]).sum(-1)
        objectives[flows.min(-1) < -1e-9] = np.inf
        best = objectives.argmin(axis=-1)
        if not np.isfinite(objectives[np.arange(n),best]).all():
            raise RuntimeError("No feasible transport basis")
        plan[np.arange(n)[:,None], bases[best]] = flows[np.arange(n),best].clip(min=0)
    else:
        a = transport_equations(m)
        for i in range(n):
            result = linprog(cost[i].ravel(), A_eq=a, b_eq=target[i], bounds=(0,None), method="highs")
            if not result.success:
                raise RuntimeError(result.message)
            plan[i] = result.x.clip(min=0)
    plan = plan.reshape(n,m,m)
    if not np.allclose(plan.sum(-1),left,atol=1e-7) or not np.allclose(plan.sum(1),right,atol=1e-7):
        raise RuntimeError("Transport violated the prescribed marginals")
    return plan


def designs(proxy, marginal, cost, distance):
    n, _, m = proxy.shape
    same = np.broadcast_to(np.arange(m), (n,m))
    geometry = minimum_matching(distance)
    paired = minimum_matching(cost)
    proxy_order = order_matching(proxy[:,0], proxy[:,1])
    risk_order = order_matching(marginal[:,0], marginal[:,1])
    left, right = probabilities(marginal[:,0]), probabilities(marginal[:,1])
    uniform = np.full_like(cost, 1/(m*m))
    marginal_joint_cost = np.sqrt(marginal[:,0,:,None]**2 + marginal[:,1,None,:]**2)
    # A stronger design may use different sampling probabilities on the two sides.
    # Derive its cross residual product from the same fitted second moments.
    covariance = 0.5 * (marginal_joint_cost**2 - cost**2)
    bound = marginal[:,0,:,None] * marginal[:,1,None,:]
    covariance = np.clip(covariance,-bound,bound)
    transport_cost = -covariance / (left[:,:,None] * right[:,None,:])
    return {
        "independent": (uniform,False),
        "same_seed": (match_distribution(same),False),
        "geom_raw": (match_distribution(geometry),False),
        "independent_cv": (uniform,True),
        "same_seed_cv": (match_distribution(same),True),
        "geom_cv": (match_distribution(geometry),True),
        "proxy_rank": (match_distribution(proxy_order),True),
        "marginal_is": (left[:,:,None] * right[:,None,:],True),
        "risk_rank": (match_distribution(risk_order, probabilities(on_edges(marginal_joint_cost,risk_order))),True),
        "fixed_active": (match_distribution(same,probabilities(on_edges(cost,same))),True),
        "geom_active": (match_distribution(geometry,probabilities(on_edges(cost,geometry))),True),
        "joint_uniform": (match_distribution(paired),True),
        "joint": (match_distribution(paired,probabilities(on_edges(cost,paired))),True),
        "covariance_ot": (transport_with_margins(transport_cost,left,right),True),
    }


def exact_evaluation(prob, proxy, score, reference_arms, uniforms):
    """Enumerate the design distribution only after the distribution has been fixed."""
    n, _, m = score.shape
    left, right = prob.sum(axis=2), prob.sum(axis=1)
    if min(left.min(), right.min()) <= 0 or not np.allclose(left.sum(axis=1), 1):
        raise ValueError("Both candidate marginals must have full support")
    mean_proxy = proxy.mean(-1)
    baseline = mean_proxy[:,0] - mean_proxy[:,1]
    resid = score - proxy
    estimated = (baseline[:,None,None] + resid[:,0,:,None] / (m*left[:,:,None])
                 - resid[:,1,None,:] / (m*right[:,None,:]))
    true_delta = score[:,0].mean(-1) - score[:,1].mean(-1)
    exp_est = (prob * estimated).sum((1,2))
    if not np.allclose(exp_est, true_delta, rtol=0, atol=1e-7):
        raise RuntimeError("Finite-bank unbiasedness check failed")
    ref_delta = reference_arms[:,0] - reference_arms[:,1]
    pi_il = (prob * (estimated > 0)).sum((1,2))
    policy_value = reference_arms[:,1] + pi_il * ref_delta
    centered = estimated - true_delta[:,None,None]
    mse = (prob * centered**2).sum((1,2))
    reference_mse = mse + (true_delta-ref_delta)**2
    abs_error = (prob*np.abs(centered)).sum((1,2))
    cdf = np.cumsum(prob.reshape(n,-1),axis=-1)
    cdf[:,-1] = 1
    sample_index = (uniforms[:,:,None] >= cdf[None,:,:]).sum(axis=-1)
    samples = np.take_along_axis(estimated.reshape(n,-1), sample_index.T, axis=1).T
    return {"mse":mse, "ref_mse":reference_mse, "mae":abs_error,
            "value":policy_value, "regret":reference_arms.max(-1)-policy_value,
            "draw":samples.astype(np.float32)}
