"""Conservative nonbranching roads, sampled occupation intervals and gap labels."""

import numpy as np
from collections import Counter


def corridor(edges):
    start = Counter(a for _, a, b in edges)
    end = Counter(b for _, a, b in edges)
    ids = {i: i for row in edges for i in row}

    def root(i):
        while ids[i] != i:
            ids[i] = ids[ids[i]]
            i = ids[i]
        return i

    for c, a, b in edges:
        if start[a] == end[b] == 1:
            ids[root(b)] = ids[root(a)] = root(c)
    return {i: root(i) for i in ids}


def relation(a, b, tol=1):
    if a is None or b is None:
        return -1
    if a[1] + tol < b[0]:
        return 0
    if b[1] + tol < a[0]:
        return 1
    return -1


def interval(active):
    t = np.flatnonzero(active)
    if (
        not len(t)
        or t[0] == 0
        or t[-1] == len(active) - 1
        or np.diff(t).max(initial=0) > 1
    ):
        return None
    return int(t[0]), int(t[-1])


def stable(x, n=4):
    dest = x[-1]
    if dest < 0 or not np.all(x[-n:] == dest):
        return -1, -1
    time = len(x) - 1
    while time > 0 and x[time - 1] == dest:
        time -= 1
    return int(dest), time


def signatures(index):
    d = {}
    return np.array([-1 if i is None else d.setdefault(i, len(d)) for i in index])


def dual(p, q, k):
    return 1 - (1 - p) ** k - (1 - q) ** k + (1 - p - q) ** k
