"""Verify the local index and break down unassigned plans. Does not rewrite any trajectory."""

from intent_audit import group, read_table, coverage, pair, HERE, LOCAL, N, np, json, ORDER


def diagnostics():
    summary = json.loads((HERE / "summary.json").read_text())
    with np.load(LOCAL / "scene-index.npz") as a:
        idx = a["group"]
        ix = np.repeat(np.arange(N), np.diff(a["offset"]))
        primary = a["primary"]
        speed = a["pace"]
        tiers = a["tier"]
        matched = a["origin_match"]
    assert len(np.unique(idx)) == len(idx)
    ns = 1 + int(idx.max())
    assigned = np.zeros(ns, "u1")
    standard = np.full(ns, -1, "i1")
    reasons = np.zeros(ns, "u1")
    for k in ORDER[:5]:
        a = read_table(k)
        keys = group(k)
        p = np.load(LOCAL / (k + "-labels.npy"), mmap_mode="r")
        assert np.array_equal(p[:, :3], a[:, :3]) and np.array_equal(keys, p[:, 6])
        assert (np.isin(standard[keys], [-1]) | (standard[keys] == a[:, 3])).all()
        standard[keys] = a[:, 3]
        if k == "behavior":
            np.bitwise_or.at(
                reasons,
                keys,
                np.where(np.isin(a[:, 2], [8, 9]), 1, np.where(a[:, 2] >= 10, 2, 0)).astype("u1"),
            )
        if k in ("grid", "archive", "full"):
            np.bitwise_or.at(reasons, keys, np.where(p[:, 4] < 0, 4, 0).astype("u1"))
        np.bitwise_or.at(assigned, keys, np.where(p[:, 4] >= 0, 1 << p[:, 4].clip(0), 0).astype("u1"))
    shape = standard[idx]
    assert (shape >= 0).all()
    conflict = np.array([i.bit_count() > 1 for i in range(256)])[assigned[idx]]
    r = reasons[idx]
    # Disjoint attribution. Prefer explicit return / offset before other review reasons.
    reason = np.select([(r & 1) > 0, (r & 2) > 0, (r & 4) > 0, conflict], [1, 2, 3, 4], default=0)
    assert np.array_equal(reason > 0, primary < 0)
    out = dict(
        review=np.bincount(reason, minlength=5).tolist(),
        shape=coverage(ix, shape),
        outside_shape=coverage(ix[matched == 0], shape[matched == 0]),
        strict_conditional=np.bincount(tiers, minlength=4).tolist(),
        map_shape_matrix=pair(np.where(primary < 0, 8, primary).astype(int), shape, 9, 8),
    )
    hit = primary >= 0
    out["changed"] = int(np.sum(hit & (primary != shape)))
    out["all_lane_changes_conditional"] = bool(np.all(tiers[(primary == 4) | (primary == 6)] == 2))
    out["shape_left_right_no_change"] = int(
        np.sum(((shape == 4) | (shape == 6)) & hit & (primary != 4) & (primary != 6))
    )
    assert (primary[hit & (primary < 4)] == speed[hit & (primary < 4)]).all()
    assert np.count_nonzero(matched == 0) == summary["inventory"]["sizes"]["v2"]["outside_both"]
    assert out["review"][0] == summary["v2"]["all"]["with_id"]
    summary["checks"] = out
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        "review", out["review"], "changed", out["changed"], "turn/lane", out["shape_left_right_no_change"]
    )
    print(
        "shape",
        out["shape"]["paired_frames"],
        out["shape"]["three_plus"],
        out["outside_shape"]["paired_frames"],
    )


if __name__ == "__main__":
    diagnostics()
