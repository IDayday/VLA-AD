"""Exact expectations under within-frame sampling without replacement. Geometry proxy only."""

import numpy as np
from scipy.special import gammaln
from intent_audit import group, read_table, HERE, LOCAL, N, json, ORDER


def logchoose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(np.maximum(0, n - k) + 1)


def compare(h, k):
    n = h.sum(axis=1)[:, None]
    k = k[:, None]
    assert (k > 0).all() and (n >= k).all()

    def chance(r):
        return np.where(r < k, 0.0, np.exp(logchoose(r, k) - logchoose(n, k))).clip(0, 1)

    unique = (1.0 - chance(n - h)).sum(1)
    several = (1.0 - chance(h).sum(1)).clip(0, 1)
    assert np.max(abs(unique[k[:, 0] == 1] - 1), initial=0) < 1.0e-7
    assert np.max(abs(several[k[:, 0] == 1]), initial=0) < 1.0e-7
    return dict(
        expected_classes_per_frame=round(float(unique.mean()), 5),
        expected_multi=round(float(several.sum()), 3),
        share_pct=round(float(several.mean()) * 100, 3),
    )


def table(rows, code):
    return np.bincount(rows.astype("i8") * 8 + code, minlength=N * 8).reshape(N, 8)


def main():
    with np.load(LOCAL / "scene-index.npz") as a:
        keep = a["origin_match"] == 0
        keys = a["group"][keep]
        rows = np.repeat(np.arange(N), np.diff(a["offset"]))[keep]
    codes = np.full(max(int(group(k).max()) for k in ORDER[:5]) + 1, -1, "i1")
    for k in ORDER[:5]:
        codes[group(k)] = read_table(k)[:, 3]
    assert (codes[keys] >= 0).all()
    s = read_table("sta")
    sta = table(s[:, 0], s[:, 3])
    our = table(rows, codes[keys])
    available = np.minimum(sta.sum(1), our.sum(1))
    result = {}
    for lim in (1, 2):
        ok = available >= lim
        k = available[ok]
        result[str(lim)] = dict(
            shared_frames=len(k),
            budget_per_pool=int(k.sum()),
            published=compare(sta[ok], k),
            v2_outside=compare(our[ok], k),
        )
    summary = json.loads((HERE / "summary.json").read_text())
    summary["matched_shape"] = result
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()
