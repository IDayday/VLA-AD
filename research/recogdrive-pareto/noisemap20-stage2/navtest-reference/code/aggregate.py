"""Export only anonymous session totals from all 16 pre-registered S0 shards."""

from pathlib import Path
import os
import argparse
import json
import numpy as np
from extract_reference import sha

KEYS = dict(
    NC="no_at_fault_collisions",
    DAC="drivable_area_compliance",
    progress="ego_progress",
    TTC="time_to_collision_within_bound",
    comfort="comfort",
    DDC="driving_direction_compliance",
    PDMS="score",
)


def read(p):
    return json.loads(p.read_bytes())


def collect(p, events, idx):
    n = len(events)
    rows = [None] * n
    inputs = []
    for k in range(16):
        source = p / f"scores-{k}.json"
        inputs.append(sha(source))
        one = read(source)
        want = [
            j for i in list(range(0, n, 32))[k::16] for j in range(i, min(i + 32, n))
        ]
        assert [j for j, _ in one] == want
        for j, s in one:
            assert rows[j] is None and set(s) == set(KEYS.values())
            rows[j] = s
    fields = {k: np.array([r[v] for r in rows]) for k, v in KEYS.items()}
    assert all(
        np.isfinite(t).all() and t.min() >= 0 and t.max() <= 1 + 1e-8
        for t in fields.values()
    )
    nc, dac, ep, ttc, comfort, ddc, v = fields.values()
    np.testing.assert_allclose(
        v, nc * dac * (5 * ep + 5 * ttc + 2 * comfort) / 12, atol=1e-7
    )
    ok = (np.stack([nc, dac, ttc, comfort, ddc]) >= 1 - 1.0e-6).all(0)
    fields.update(F=ok, R=v * ok, F90=ok * (v >= 0.9), zero=v == 0)
    return dict(
        shards=inputs,
        sums={k: np.bincount(idx, weights=r).tolist() for k, r in fields.items()},
    ), fields


def aggregate(root, more):
    meta = Path(os.environ["BANK_ROOT"]) / "meta"
    events = read(meta / "test_s0.json")
    train = read(meta / "train103.json")
    assert len(events) == 12146 and len({r["token"] for r in events}) == 12146
    for k in ("log", "token"):
        assert not {r[k] for r in events} & {r[k] for r in train}
    groups = [r["log"].rsplit("_", 2)[0] for r in events]
    assert len(set(groups)) == 44 and not set(groups) & {
        r["log"].rsplit("_", 2)[0] for r in train
    }
    # The order is only a common key across policies, with no released mapping.
    ix = {
        k: i
        for i, k in enumerate(
            np.random.default_rng(6175).permutation(sorted(set(groups)))
        )
    }
    ids = np.array([ix[k] for k in groups])
    doc = dict(
        frames=len(events),
        logs=len({r["log"] for r in events}),
        scenes_per_session=np.bincount(ids).tolist(),
        overlap=dict(train_token=0, train_log=0, train_session=0),
        manifest=sha(meta / "test_s0.json"),
        feature_index=sha(meta.parent / "cache17e/verified.json"),
        protocol=sha(Path(__file__).with_name("protocol.md")),
        reference=read(root / "reference.json"),
        recheck=read(root / "aligned.json"),
        policies={},
    )
    d = Path(os.environ["D"])
    expected = read(d / "summary.json")["IL_navtest"]
    assert doc["reference"]["IL"]["fingerprint"] == expected["weights"]
    for name in ["IL", "RL", *more]:
        src = (
            Path(os.environ["P1"]) / "il-test"
            if name == "IL"
            else root / ("released" if name == "RL" else name)
        )
        item, fields = collect(src, events, ids)
        if name == "IL":
            for k, key in {**KEYS, "F": "F"}.items():
                np.testing.assert_allclose(
                    fields[k].mean(), expected[key], atol=1.0e-10, rtol=0
                )
        print(name, {k: round(a.mean() * 100, 4) for k, a in fields.items()})
        doc["policies"][name] = item
    file = root / ("sessions.json" if not more else "endpoints.json")
    file.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("more", nargs="*")
    a = p.parse_args()
    aggregate(a.root, a.more)
