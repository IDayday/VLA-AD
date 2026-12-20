"""Finite toy check for task 2. Run with python -B exploration_check.py.

One fixed context, frozen generator, no training. The policy is categorical
softmax with one free logit per request. We evaluate at logits log(PI).
Each of four independent pairs draws a non-reference challenger z ~ q and
a uniform key, with replacement. The reference and challenger share the key.
q is fixed, positive for every challenger and not differentiated. Each pair
costs two rewards. All outcomes are enumerated, with floating point arithmetic.

The objective gradient targets stochastic deployment J = sum_i PI_i * Q_i.
The acquisition diagnostic instead recommends the largest sample mean of
paired improvement over the incumbent among queried challengers, or keeps
the incumbent if none is positive. This is a recommendation after observing
feedback, not the result of an RL update or a guarantee for an unseen scene.
"""
import itertools
import json
import math

PI = (0.799, 0.200, 0.001)
# Rows are requests, columns are equiprobable common noise keys. The frequent
# challenger is always worse than the incumbent. The rare one is always better.
REWARD = (
    (0.56, 0.64, 0.54, 0.66),
    (0.30, 0.44, 0.34, 0.52),
    (0.81, 0.96, 0.88, 0.95),
)
PAIRS = 4
ACTIONS = tuple(range(len(PI)))
KEYS = tuple(range(len(REWARD[0])))
R = max(ACTIONS, key=PI.__getitem__)
OTHERS = tuple(z for z in ACTIONS if z != R)
Q = tuple(math.fsum(row) / len(KEYS) for row in REWARD)
BEST = max(ACTIONS, key=Q.__getitem__)
J = math.fsum(p * v for p, v in zip(PI, Q))
# Exact derivative of J w.r.t. the logits.
GRAD = tuple(p * (v - J) for p, v in zip(PI, Q))


def close(x, y):
    if not math.isclose(x, y, abs_tol=1e-11, rel_tol=1e-10):
        raise AssertionError((x, y))


def norm2(v):
    return math.fsum(t * t for t in v)


def difference(z, k):
    return REWARD[z][k] - REWARD[R][k]


def numerator(z, k):
    # grad PI_z * (reward_z - reward_r). Summing over z removes the
    # baseline by sum_z grad PI_z = 0. The omitted r term is identically 0.
    return tuple(PI[z] * ((i == z) - PI[i]) * difference(z, k) for i in ACTIONS)


def coefficients():
    # A_z = PI_z^2 ||grad log PI_z||^2 E[D_z^2].
    return {z: math.fsum(norm2(numerator(z, k)) for k in KEYS) / len(KEYS)
            for z in OTHERS}


def evaluate(q, coeff):
    close(math.fsum(q.values()), 1.0)
    if set(q) != set(OTHERS) or min(q.values()) <= 0:
        raise ValueError("full challenger support required")
    outcomes = [(z, k, q[z] / len(KEYS), tuple(u / q[z] for u in numerator(z, k)))
                for z in OTHERS for k in KEYS]
    for i in ACTIONS:
        close(math.fsum(p * g[i] for _, _, p, g in outcomes), GRAD[i])
    m2 = math.fsum(p * norm2(g) for _, _, p, g in outcomes)
    close(m2, math.fsum(coeff[z] / q[z] for z in OTHERS))
    # Cauchy lower bound. This exact nonnegative gap also proves optimality
    # for any full-support q, without relying on a numerical grid.
    c = math.fsum(math.sqrt(coeff[z]) for z in OTHERS)
    gap = math.fsum((math.sqrt(coeff[z]) - c*q[z])**2 / q[z] for z in OTHERS)
    close(m2, c*c + gap)

    mass, hit, regret, trace = [], [], [], []
    for trial in itertools.product(outcomes, repeat=PAIRS):
        p = math.prod(item[2] for item in trial)
        mass.append(p)
        sampled = {R: [0.0]}
        for z, k, _, _ in trial:
            sampled.setdefault(z, []).append(difference(z, k))
        chosen = max(sampled, key=lambda z: math.fsum(sampled[z]) / len(sampled[z]))
        hit.append(p * (BEST in sampled))
        regret.append(p * (Q[BEST] - Q[chosen]))
        error = tuple(math.fsum(o[3][i] for o in trial) / PAIRS - GRAD[i] for i in ACTIONS)
        trace.append(p * norm2(error))
    close(math.fsum(mass), 1.0)
    discovered = math.fsum(hit)
    expected_regret = math.fsum(regret)
    close(discovered, 1 - (1 - q[BEST])**PAIRS)
    # Specific to this toy: every key preserves the ranking of the three arms.
    close(expected_regret, (Q[BEST] - Q[R]) * (1 - discovered))
    close(math.fsum(trace), (m2 - norm2(GRAD)) / PAIRS)
    return dict(q=q, mean_gradient=list(GRAD), single_pair_second_moment=m2,
                second_moment_above_minimum=gap, mean_gradient_trace_variance=math.fsum(trace),
                discover_best_probability=discovered, expected_simple_regret=expected_regret)


def main():
    close(math.fsum(PI), 1.0)
    coeff = coefficients()
    c = math.fsum(math.sqrt(v) for v in coeff.values())
    # Oracle diagnostic. The coefficients use all rewards and are not available
    # before exploration in a real training problem.
    optimal = evaluate({z: math.sqrt(coeff[z])/c for z in OTHERS}, coeff)
    uniform = evaluate({z: 1/len(OTHERS) for z in OTHERS}, coeff)
    close(optimal["single_pair_second_moment"], c*c)
    if not (optimal["mean_gradient_trace_variance"] < uniform["mean_gradient_trace_variance"]
            and optimal["discover_best_probability"] < uniform["discover_best_probability"]
            and optimal["expected_simple_regret"] > uniform["expected_simple_regret"]):
        raise AssertionError("the planned counterexample did not hold")
    print(json.dumps(dict(
        scope="Toy only. Fixed softmax, frozen generator, no GRPO, no driving data.",
        pairs=PAIRS, feedback_calls=2*PAIRS, trial_outcomes=(len(KEYS)*len(OTHERS))**PAIRS,
        pi=PI, Q=Q, reference=R, best=BEST, objective=J,
        oracle_min_second_moment=optimal, uniform_challenger=uniform,
    ), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
