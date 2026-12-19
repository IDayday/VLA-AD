"""Anonymous metrics for the eight user-defined IDs. Optional sparse, private per-record index."""

from layers import ROOT, OUT, HERE, NAMES, np, json, Counter, pace
from count_exact import ORDER, N, get

LOCAL = HERE / "local"


def read_table(k):
    return np.load(OUT / (k + ".table.npy"), mmap_mode="r")


def group(k):
    return np.load(OUT / (k + ".ids.npy"), mmap_mode="r")


def pair(x, y, n=8, m=8):
    return np.bincount(x.astype("i8") * m + y, minlength=n * m).reshape(n, m).tolist()


def coverage(ix, labels):
    assert labels.min() >= -1 and labels.max() <= 7
    good = labels >= 0
    mask = np.zeros((N, 8), bool)
    mask[ix[good], labels[good]] = True
    hist = np.bincount(mask.sum(1), minlength=9)
    by_scene = mask.sum(0)
    amount = np.bincount(labels[good], minlength=8)
    n = mask.astype("i4")
    return dict(
        records=len(labels),
        with_id=int(good.sum()),
        review=int((~good).sum()),
        ids=amount.tolist(),
        scenes=by_scene.tolist(),
        frames_by_classes=hist.tolist(),
        paired_frames=int(hist[2:].sum()),
        three_plus=int(hist[3:].sum()),
        class_frame_pairs=int(by_scene.sum()),
        coexist=(n.T @ n).tolist(),
    )


def audit():
    parsed = json.loads((OUT / "sizes.json").read_text())
    stats = json.loads((LOCAL / "verified.json").read_text())
    d = dict(names=NAMES, inventory=parsed, run=stats)
    t = np.load(LOCAL / "round.npy")
    assert t.shape == (144088, 13)
    d["round"] = {
        k: coverage(t[:, 0], t[:, j])
        for k, j in [("shape_plan", 2), ("shape_tracked", 3), ("primary", 4), ("pace", 5)]
    }
    d["round"].update(
        tracked_by_primary=pair(t[:, 4], t[:, 3]),
        pace_by_primary=pair(t[:, 4], t[:, 5], 8, 4),
        mismatches=int(sum(t[:, 3] != t[:, 4])),
        plan_track_disagree=int(sum(t[:, 2] != t[:, 3])),
        hc_one=int(t[:, 11].sum()),
        lk_one=int(t[:, 12].sum()),
    )
    led = [
        json.loads(l) for l in (ROOT / "interact19/interaction_bank/events.jsonl").read_bytes().splitlines()
    ]
    d["moving_lead"] = dict(sum((Counter(q) for i, q in led if q.get("moving")), Counter()))
    groups = ORDER[:5]
    ng = max(int(group(k).max()) for k in ORDER) + 1
    flags = np.zeros(ng, "u2")
    sid = np.full(ng, -1, "i4")
    grade = np.zeros(ng, "u1")
    lookup = np.array([i.bit_count() for i in range(256)], "i1")
    bitid = np.array([i.bit_length() - 1 if i.bit_count() == 1 else -1 for i in range(256)], "i1")
    copy = np.zeros(ng, "u1")
    copy[group("sta")] = 1
    copy[group("expert")] |= 2
    attrib = {}
    seen = np.zeros(ng, bool)
    speed = np.full(ng, -1, "i1")
    for k in groups:
        a = read_table(k)
        key = group(k)
        sid[key] = a[:, 0]
        if k == "grid":
            y = a[:, 10]
            u = a[:, 3]
            px = np.concatenate([pace(p) for b, p, c in get(k)])
            d["grid_tracked"] = coverage(a[:, 0], a[:, 5])
            d["grid_shape"] = coverage(a[:, 0], a[:, 4])
            d["grid_own_tracked"] = coverage(a[a[:, 2] != 30, 0], a[a[:, 2] != 30, 5])
        elif k in ("full", "archive"):
            y = a[:, 5]
            u = a[:, 3]
            px = a[:, 6 if k == "full" else 4]
        else:
            px = np.concatenate([pace(p) for b, p, c in get(k)])
            u = a[:, 3]
            if k == "behavior":
                y = np.where(a[:, 2] < 0, px, np.where(a[:, 2] < 8, a[:, 2], -1))
                d["detours"] = dict(
                    returns=int(np.isin(a[:, 2], [8, 9]).sum()), offset=int((a[:, 2] >= 10).sum())
                )
            else:
                o = np.lexsort((a[:, 1], a[:, 0]))
                assert np.array_equal(a[o, :2], t[:, :2]) and np.array_equal(a[o, 3], t[:, 2])
                tracked = np.empty(len(t), int)
                tracked[o] = t[:, 4]
                y = np.where(tracked >= 4, tracked, px)
                tracked_speed = np.empty(len(t), int)
                tracked_speed[o] = t[:, 5]
                d["round"]["motion_vs_plan"] = pair(y, tracked)
        strict = a[:, 4] == 0 if k in ["full", "interaction", "behavior"] else np.ones(len(a), bool)
        np.bitwise_or.at(grade, key, np.where(strict, 1, 2).astype("u1"))
        bits = np.where(y < 0, 256, 1 << np.maximum(y, 0)).astype("u2")
        np.bitwise_or.at(flags, key, bits)
        speed[key] = px
        group_metrics = dict(shape=coverage(a[:, 0], u), primary=coverage(a[:, 0], y))
        if k == "interaction":
            fresh = ~seen[key]
            unique = np.unique(key[fresh], return_index=True)[1]
            filt = np.flatnonzero(fresh)[unique]
            group_metrics["new_tracked"] = coverage(a[filt, 0], tracked[filt])
        attrib[k] = group_metrics
        # Source addressing follows the original ledger. Keep every record in its original order.
        sl = np.column_stack(
            [
                a[:, :3],
                a[:, 4] if k in ["behavior", "interaction", "full"] else np.zeros(len(a), int),
                y,
                px,
                key,
            ]
        ).astype("i4")
        np.save(LOCAL / (k + "-labels.npy"), sl)
        seen[key] = True
    d["by_source"] = attrib
    labels = bitid[flags & 255]
    # Require unanimous positive support. Preserve uncertainty even in case of conflicting receipts.
    conflict = lookup[flags & 255] > 1
    labels[(flags & 256) > 0] = -1
    v2 = sid != -1
    assert v2.sum() == parsed["sizes"]["v2"]["exact"]
    common = (grade & 1) > 0
    assert common.sum() == parsed["sizes"]["v2_strict"]["exact"]
    assert np.all(speed[v2] >= 0)
    d["v2"] = {}
    for name, pick in [
        ("all", v2),
        ("strict", common),
        ("outside", v2 & (copy == 0)),
        ("outside_strict", common & (copy == 0)),
    ]:
        d["v2"][name] = coverage(sid[pick], labels[pick])
        d["v2"][name]["pace_by_primary"] = pair(
            labels[pick & (labels >= 0)], speed[pick & (labels >= 0)], 8, 4
        )
        d["v2"][name]["conflicting_ids"] = int((conflict & pick).sum())
        d["v2"][name]["unresolved_evidence"] = int(((flags & 256 > 0) & pick).sum())
        assert d["v2"][name]["records"] == d["v2"][name]["with_id"] + d["v2"][name]["review"]
    ix = np.flatnonzero(v2)
    order = ix[np.argsort(sid[ix], kind="stable")]
    np.savez_compressed(
        LOCAL / "scene-index.npz",
        offset=np.r_[0, np.bincount(sid[ix], minlength=N).cumsum()],
        group=order.astype("i4"),
        primary=labels[order],
        pace=speed[order],
        tier=grade[order],
        origin_match=copy[order],
    )
    sta = read_table("sta")
    d["drive_plan_shape"] = coverage(sta[:, 0], sta[:, 3])
    v1 = read_table("v1")
    d["v1"] = {
        name: coverage(v1[pick, 0], v1[pick, 4])
        for name, pick in [
            ("released", v1[:, 2] == 0),
            ("added", v1[:, 2] != 0),
            ("fused", np.ones(len(v1), bool)),
        ]
    }
    out = HERE / "summary.json"
    out.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
    print("completed", d["v2"]["all"]["ids"], d["v2"]["all"]["review"], flush=True)


if __name__ == "__main__":
    audit()
