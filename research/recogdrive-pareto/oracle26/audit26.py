"""Replay GT on every link and compare one-candidate V2 replays to the joined metric arrays."""

import json, time, pickle
import numpy as np
import pandas as pd
from base26 import W, N, R, read, load, save
import base26 as b
from dynamics26 import rp, simulate, cm, vector
from initial26 import times
from merge26 import packed


def main():
    b.common()
    rp.init()
    t = times()
    U = packed(W / "inputs.npz")
    I, M = U["I"], U["M"]
    table = pd.read_csv(
        R / "gt18/navtrain_gt_epdms.csv.gz", dtype={"token": str, "prev": str}, keep_default_na=False
    ).sort_values("row", ignore_index=True)
    assert np.array_equal(table.token, b.tokens) and np.array_equal(table.row, np.arange(N))
    orig = np.full(N, -1)
    for q in b.segments:
        ids = np.array(q["ids"])
        assert len(np.unique(b.split[ids])) == 1
        assert np.all(np.rint(np.diff(t[ids]) / 1.0e5) == 5)
        orig[ids[1:]] = ids[:-1]
    now = np.flatnonzero(orig >= 0)
    assert len(now) == 85216
    assert np.array_equal(table.prev, np.where(orig < 0, "", b.tokens[orig]))
    assert np.max(abs(t / 1e6 - table.start_time)) < 1e-6
    expected = table.two_frame_extended_comfort.replace("", np.nan).to_numpy(float)
    assert np.array_equal(np.isfinite(expected), orig >= 0)
    m = table[rp.COLUMNS].to_numpy(float)
    w = m[:, 4:] @ np.array([5, 5, 2, 2])
    scale = m[:, :4].prod(1)
    score = scale * (w + 2 * np.nan_to_num(expected)) / (14 + 2 * np.isfinite(expected))
    assert np.max(abs(score - table.score)) < 1e-10
    assert abs(100 * score.mean() - load(R / "gt18/summary.json")["all"]["score"]) < 1.0e-10
    print("GT formula", score.mean() * 100, time.ctime(), flush=True)
    kind = read("kind")
    rng = np.random.default_rng(26)
    ids = np.concatenate(
        [rng.choice(np.flatnonzero(kind == k), size=6, replace=False) for k in np.unique(kind)]
    )
    source = read("sources", "labels8_19/private")[read("parent")]
    ids = np.r_[
        ids,
        np.concatenate(
            [
                rng.choice(np.flatnonzero(((source & bit) > 0) & (kind <= 2)), size=5, replace=False)
                for bit in (1, 2, 4, 8, 16)
            ]
        ),
    ]
    dm = []
    dz = []
    dg = []
    plans = np.array([row["gt"] for row in b.rows], "f4")
    for j in ids:
        i = np.searchsorted(b.off, j, side="right") - 1
        x = rp.Replay(dict(b.rows[i], i=i, prev=None), b.rows, None, None)
        assert np.array_equal(vector(x.c.ego_state), I[i]) and x.c.ego_state.time_us == t[i]
        dg.append(float(np.max(abs(x.c.human_trajectory.poses - plans[i]))))
        z0, _, m0 = x.official(b.plan[j])
        z = simulate(b.plan[j : j + 1], I[i : i + 1], t[i : i + 1])[0]
        dm.append(float(np.max(abs(m0 - M[j]))))
        dz.append(float(np.max(abs(z0 - z))))
    print(
        "replayed", len(ids), "metric", max(dm), "state", max(dz), "GT", max(dg), time.ctime(), flush=True
    )
    z = np.empty((N, 41, 11))
    for k in range(0, N, 896):
        sl = slice(k, k + 896)
        z[sl] = simulate(plans[sl], I[sl], t[sl])
    ec = np.full(N, np.nan)
    for k in range(0, len(now), 2048):
        ix = now[k : k + 2048]
        ec[ix] = cm.ego_is_two_frame_extended_comfort(z[ix, :-5], z[orig[ix], 5:], np.arange(36) * 0.1)
    diff = np.flatnonzero((orig >= 0) & (ec != expected))
    print("GT mismatch", len(diff), diff[:8])
    for i in diff:

        def actual(j):
            c = pickle.loads(rp.raw(b.rows[j]))
            return rp.sim(c, c.human_trajectory.poses[None])

        ec[i] = rp.ec(actual(i), actual(orig[i]), 5)[0, 0]
    assert np.array_equal(ec, expected, equal_nan=True)
    again = scale * (w + 2 * np.nan_to_num(ec)) / (14 + 2 * np.isfinite(ec))
    assert np.max(abs(again - table.score)) < 1e-10
    save(W / "gt.npz", prev=orig, score=again, m=m, ec=ec)
    report = dict(
        gt_score=100 * again.mean(),
        gt_links=len(now),
        gt_ec=100 * np.nanmean(ec),
        gt_precision_recheck=len(diff),
        gt_remaining_mismatch=0,
        scalar_n=len(ids),
        scalar_metric_max_abs=max(dm),
        scalar_state_max_abs=max(dz),
        gt_max_pose_delta_sample=max(dg),
    )
    print(report, flush=True)
    assert max(dm) < 1e-6 and max(dz) < 1e-6
    (W / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
