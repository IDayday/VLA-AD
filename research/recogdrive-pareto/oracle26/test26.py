"""Exhaustive tiny chain tests, including cropped subsequences and tied V1 choices."""

import itertools
import numpy as np
from solve26 import solve, MODES


def test():
    rng = np.random.default_rng(2612)
    cases = 0
    for _ in range(80):
        n = 5
        count = rng.integers(1, 5, size=n)
        off = np.r_[0, count.cumsum()]
        scores = rng.integers(0, 4, size=off[-1]) / 3
        met = rng.choice([0.0, 0.5, 1.0, 1.0, 1.0, 1.0], (off[-1], 8))
        elig = rng.random(off[-1]) < 0.56
        edges = [None] + [rng.random((s, t)) < 0.6 for s, t in zip(count, count[1:])]
        for mode in MODES:
            rows = solve(list(range(n)), edges, mode, off, elig, met, scores)
            expected = []
            for i, j in zip(off, off[1:]):
                good = np.arange(i, j)
                if mode in ("matched", "high") and not elig[good].any():
                    expected.append([-1])
                    continue
                if mode == "high":
                    good = good[elig[good]]
                if mode == "pdms_first":
                    good = good[scores[good] == scores[good].max()]
                expected.append(good)

            def value(picks):
                total = 0.0
                for i, u in enumerate(picks):
                    if u < 0:
                        continue
                    m = met[u]
                    s = 5 * m[4] + 5 * m[5] + 2 * m[6] + 2 * m[7]
                    if i and picks[i - 1] != -1:
                        s = (s + 2 * int(edges[i][picks[i - 1] - off[i - 1], u - off[i]])) / 16
                    else:
                        s /= 14
                    total += s * np.prod(m[:4])
                    if mode == "balanced":
                        total += scores[u]
                return total

            want = max(value(p) for p in itertools.product(*expected))
            got = np.full(n, -1, dtype=int)
            for i, j, *_ in rows:
                got[i] = j
            assert all(j in expected[i] for i, j in enumerate(got))
            observed = sum(r[2] + (scores[r[1]] if mode == "balanced" else 0) for r in rows)
            assert abs(want - value(got)) < 1.0e-11 and abs(observed - want) < 1.0e-11
            cases += 1
    print("brute force comparisons", cases)


if __name__ == "__main__":
    test()
