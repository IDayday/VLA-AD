"""Diagnostics only. Keep the reference threshold and training files unchanged."""

from intent_audit import group, read_table, HERE, LOCAL, N, np, json, ORDER, get


def evaluate():
    summary = json.loads((HERE / "summary.json").read_text())
    with np.load(LOCAL / "scene-index.npz") as a:
        keys = a["group"]
        primary = a["primary"]
        ix = np.repeat(np.arange(N), np.diff(a["offset"]))
    size = int(keys.max()) + 1
    flags = np.zeros((3, size), dtype="u2")
    reason = np.zeros(size, "u1")
    thresholds = [10, 20, 30]
    for k in ORDER[:5]:
        tab = read_table(k)
        id0 = group(k)
        ref = np.load(LOCAL / (k + "-labels.npy"), mmap_mode="r")
        if k in ("behavior", "interaction"):
            y = ref[:, 4]
            bits = np.where(y < 0, 256, 1 << y.clip(min=0)).astype("u2")
            for m in range(3):
                np.bitwise_or.at(flags[m], id0, bits)
            continue
        yaw = np.concatenate([np.rad2deg(p[:, -1, 2]) for a, p, s in get(k)])
        ev = tab[:, -3:].copy()
        if k == "full":
            ev = np.minimum(tab[:, 8:11], tab[:, 11:14])
        left, right, uturn = ev.T
        touched = (left + right + uturn) > 0
        invalid = (~touched) & (ref[:, 4] < 0)
        jump = (k == "full") & (tab[:, 7] >= 0)
        reason0 = np.select(
            [
                invalid,
                jump & touched,
                uturn > 0,
                (left > 0) & (right > 0),
                touched & (np.maximum(left, right) < 6),
                touched,
            ],
            [1, 2, 3, 4, 5, 6],
            default=0,
        )
        # Keep the first diagnostic category only when this receipt is unresolved.
        pick = ref[:, 4] < 0
        np.maximum.at(reason, id0[pick], reason0[pick].astype("u1"))
        for m, theta in enumerate(thresholds):
            tag = np.where(
                (left >= 6) & (right == 0) & (yaw >= theta),
                5,
                np.where((right >= 6) & (left == 0) & (yaw <= -theta), 7, -1),
            )
            y = np.where(touched, np.where((~jump) & (uturn == 0), tag, -1), ref[:, 4])
            if m == 1:
                assert np.array_equal(y, ref[:, 4])
            np.bitwise_or.at(flags[m], id0, np.where(y < 0, 256, 1 << y.clip(min=0)).astype("u2"))
    ids = np.array([i.bit_length() - 1 if i.bit_count() == 1 and i < 256 else -1 for i in range(512)], "i1")
    trial = []
    for m, theta in enumerate(thresholds):
        result = ids[flags[m, keys]]
        if m == 1:
            assert np.array_equal(result, primary)
        c = result >= 0
        mask = np.zeros((N, 8), bool)
        mask[ix[c], result[c]] = True
        trial.append(
            dict(
                angle=theta,
                assigned=int(c.sum()),
                left_turn=int(mask[:, 5].sum()),
                right_turn=int(mask[:, 7].sum()),
                multi=int((mask.sum(1) >= 2).sum()),
            )
        )
    summary["checks"]["turn_sensitivity"] = trial
    summary["checks"]["uncertain_by_reason"] = np.bincount(reason[keys[primary < 0]], minlength=7).tolist()
    print(trial, summary["checks"]["uncertain_by_reason"])
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    evaluate()
