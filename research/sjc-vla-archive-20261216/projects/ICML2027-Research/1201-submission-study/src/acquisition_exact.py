"""Ex-post minimum certificates and exact decision trees for small full tables."""
from functools import lru_cache
from itertools import product
from math import inf

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


@lru_cache(maxsize=12)
def layers(bits):
    """Enumerate partial binary assignments as base-3 words; 0 is unasked."""
    if not 1 <= bits <= 12:
        raise ValueError("exponential tree solver supports up to 12 tests")
    powers = 3 ** np.arange(bits)
    codes = np.arange(3**bits)
    ternary = codes[:, None] // powers % 3
    by_free = [np.flatnonzero((ternary == 0).sum(axis=1) == free) for free in range(bits+1)]
    leaf_patterns = ((ternary[by_free[0]]-1) @ (2**np.arange(bits))).astype(int)
    return powers, ternary, by_free, leaf_patterns


def solve_tree(prior):
    """Exact optimal expected and worst-case decision trees over feasible complete tables."""
    n = int(np.log2(len(prior)))
    if len(prior) != 2**n:
        raise ValueError("one prior entry per full word required")
    powers, ternary, by_free, leaf_patterns = layers(n)
    nstates = len(ternary)
    mass, size = np.zeros(nstates), np.zeros(nstates, dtype=int)
    cost, worst = np.zeros(nstates), np.zeros(nstates, dtype=int)
    mass[by_free[0]] = prior[leaf_patterns]
    size[by_free[0]] = prior[leaf_patterns] > 0
    bayes_q, worst_q = np.full(nstates, -1, int), np.full(nstates, -1, int)
    for codes in by_free[1:]:
        powers_for_first = powers[np.argmax(ternary[codes] == 0, axis=1)]
        left, right = codes + powers_for_first, codes + 2*powers_for_first
        mass[codes] = mass[left] + mass[right]
        size[codes] = size[left] + size[right]
        unresolved = codes[size[codes] > 1]
        cost[unresolved] = np.inf
        worst[unresolved] = n+1
        for q,power in enumerate(powers):
            parents = unresolved[ternary[unresolved, q] == 0]
            left,right = parents+power, parents+2*power
            divide = (size[left] > 0) & (size[right] > 0)
            parents, left, right = parents[divide], left[divide], right[divide]
            weighted_cost = mass[parents] + cost[left] + cost[right]
            better = weighted_cost < cost[parents] - 1e-13*mass[parents]
            cost[parents[better]] = weighted_cost[better]
            bayes_q[parents[better]] = q
            max_cost = 1 + np.maximum(worst[left], worst[right])
            better = max_cost < worst[parents]
            worst[parents[better]] = max_cost[better]
            worst_q[parents[better]] = q
    return {"bayes_value": float(cost[0]/mass[0]), "worst_value": int(worst[0]),
            "support": int(size[0]), "bayes_q": bayes_q, "minimax_q": worst_q}


def class_prior(model):
    n = model.worlds * model.actions
    if n > 12:
        raise ValueError("exact tree is limited to 12 queries")
    words = np.arange(2**n)
    prior = np.zeros(len(words))
    for h,ph in enumerate(model.weights):
        prob = np.ones(len(words)) * ph
        for a in range(model.actions):
            p = (words >> (a*model.worlds)) & ((1<<model.worlds)-1)
            prob *= model.local[h, a, p]
        prior += prob
    return prior


def tree_path(tree, y):
    w, a = y.shape
    bitstring = y.T.ravel()
    paths = {}
    for mode in ("bayes_q","minimax_q"):
        code, events = 0, []
        while (q := tree[mode][code]) >= 0:
            bit = int(bitstring[q])
            events.append([int(q%w),int(q//w),bit])
            code += 3**int(q)*(1+bit)
        paths[mode] = events
    return paths


def nearest_rivals(model, y, mask):
    """For each geometry product block, find a distinct table agreeing on every test in mask."""
    truth = (y.T @ (1 << np.arange(model.worlds))).astype(int)
    ids = np.arange(len(model.bits))
    delta = ids[None, :] ^ truth[:, None]
    queried = np.asarray([(mask >> (a*model.worlds)) & (len(ids)-1) for a in range(model.actions)])
    weights = np.asarray([int(i).bit_count() for i in ids])
    distance = weights[delta]
    compatible = (model.local > 0) & ((delta & queried[:, None]) == 0)
    active = compatible.any(axis=2).all(axis=1)
    out = {}
    for h in np.flatnonzero(active):
        available = compatible[h]
        cost = np.where(available, distance, model.worlds+1)
        best = cost.argmin(axis=1)
        diff = delta[np.arange(model.actions), best]
        if diff.any():
            alts = [diff]
        else:
            # The target lies in this product. Vary exactly one action.
            # All of these are also valid complete rival tables.
            alts = []
            for a, word in zip(*np.nonzero(available & (delta > 0))):
                d = np.zeros_like(diff)
                d[a] = delta[a, word]
                alts.append(d)
        for d in alts:
            bits = sum(int(x) << (a*model.worlds) for a,x in enumerate(d) if x)
            if bits:
                out.setdefault(bits, {"geometry_index": int(model.representatives[h]),
                                      "action_words": [int(t ^ x) for t,x in zip(truth,d)]})
    return out


def minimal_cuts(cuts):
    kept = []
    for mask in sorted(set(cuts), key=lambda z:(z.bit_count(),z)):
        if not any((x & mask) == x for x in kept):
            kept.append(mask)
    return kept


def minimum_certificate(model, y):
    """Solve a finite hitting set with violated constraints generated from the product blocks."""
    n = model.worlds*model.actions
    y = np.asarray(y,int)
    truth = y.T @ (1 << np.arange(model.worlds))
    consistent = (model.local[:, np.arange(model.actions), truth] > 0).all(axis=1)
    if not consistent.any():
        return {"status": "target_outside_support"}
    mask, cuts, all_witnesses, history = 0, [], {}, []
    while True:
        rivals = nearest_rivals(model, y, mask)
        if not rivals:
            return {"status": "optimal", "minimum": mask.bit_count(),
                    "cells_wa": [[q%model.worlds,q//model.worlds] for q in range(n) if mask & (1<<q)],
                    "iterations": history, "hitting_constraints": [
                        {"difference_mask": str(c),"rival":all_witnesses[c]} for c in cuts]}
        all_witnesses.update(rivals)
        cuts = minimal_cuts([*cuts,*rivals])
        matrix = csr_matrix(np.asarray([[float(c & (1<<i) != 0) for i in range(n)] for c in cuts]))
        result = milp(np.ones(n), integrality=np.ones(n), bounds=Bounds(0,1),
                      constraints=LinearConstraint(matrix,1,inf),options={"mip_rel_gap":0.0})
        if not result.success or abs(result.mip_dual_bound-round(result.fun))>1e-6:
            raise ValueError(f"certificate search did not prove optimality: {result.message}")
        mask = sum(1<<i for i,v in enumerate(result.x) if v > .5)
        history.append({"cuts":len(cuts),"optimum_of_current_cuts":round(result.fun),
                        "integer_solver_dual_bound":float(result.mip_dual_bound)})
