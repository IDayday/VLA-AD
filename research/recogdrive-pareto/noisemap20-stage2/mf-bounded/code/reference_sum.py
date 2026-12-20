"""Join V1 CPU checks to the exact training blocks and held-out checkpoints."""
import argparse
import hashlib, json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def combine(entries):
    assert all(not r.get("bad", []) and not any(r["counts"][1:]) for r in entries)
    out = dict(
        groups=sum(r["groups"] for r in entries),
        calls=sum(r["calls"] for r in entries),
        max_abs=[max(c) for c in zip(*(r["max_abs"] for r in entries))],
        counts=[sum(c) for c in zip(*(r["counts"] for r in entries))],
        sum_abs_R=sum(r["sum_abs_R"] for r in entries),
    )
    assert max(out["max_abs"]) <= 1.0e-6
    return out


def one(root, seed, link):
    data = []
    for i, h in enumerate(link["files"]):
        raw = read(root / f"{seed}-{i:02d}.json")
        assert (raw["seed"], raw["block"], raw["file"]) == (int(seed), i, h)
        assert raw["groups"] == 400 and raw["calls"] == 25600
        data.append(raw)
    assert (
        len(data) == 64
        and [sum(v) for v in zip(*(a["online_check"] for a in data))]
        == link["check_counts"]
    )
    assert all(r["hashes"] == data[0]["hashes"] for r in data)
    assert all(not r.get("bad", []) for r in data)
    ref = combine(data)
    assert ref["calls"] == link["slots"] and ref["groups"] == link["reads"]
    return dict(
        **ref,
        hashes=data[0]["hashes"],
        blocks={
            str(i): {
                k: v
                for k, v in row.items()
                if k not in ("hashes", "bad", "seed", "block", "groups", "calls")
            }
            for i, row in enumerate(data)
        },
    )


def join(train_dir, held_dir, out):
    training = read(out / "training.json")
    held = read(out / "heldout.json")
    checks = {
        seed: one(train_dir, seed, item) for seed, item in training["seeds"].items()
    }
    results = dict(training=combine(list(checks.values())), seeds=checks)
    assert results["training"]["calls"] == training["totals"]["slots"]
    folds = {}
    for fold in ["cal", "eval"]:
        m = read(held_dir / (fold + ".json"))
        assert (
            m["file"] == held[fold]["file"]
            and m["hashes"]["scenes"] == held[fold]["replay"]["sha"]
        )
        assert (
            m["groups"] == held[fold]["frames"]
            and m["calls"] == held[fold]["single_calls"]
        )
        folds[fold] = m
    results.update(held=combine(list(folds.values())), folds=folds)
    verify(results, training, held, out)
    (out / "reference.json").write_text(
        json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(results["training"], results["held"])


def verify(results, training, held, out):
    f = out / "code/full_reference.py"
    script = hashlib.sha256(f.read_bytes()).hexdigest()
    rows = list(results["seeds"].values()) + list(results["folds"].values())
    assert all(v["hashes"]["script"] == script for v in rows)
    assert len({v["hashes"]["replay"] for v in rows}) == 1
    assert len({v["hashes"]["scenes"] for v in rows}) == 3
    for key, m in results["seeds"].items():
        r = training["seeds"][key]
        b = m["blocks"]
        assert [b[str(j)]["file"] for j in range(64)] == r["files"] and len(b) == 64
        assert [sum(c) for c in zip(*(z["online_check"] for z in b.values()))] == r[
            "check_counts"
        ]
        assert m["calls"] == r["slots"] and m["groups"] == r["reads"]
        old = combine([dict(bad=[], calls=25600, groups=400, **z) for z in b.values()])
        for k, v in old.items():
            assert m[k] == v
    for k, v in results["folds"].items():
        assert v["file"] == held[k]["file"] and v["calls"] == held[k]["single_calls"]
        assert v["hashes"]["scenes"] == held[k]["replay"]["sha"]
    for k, t in [("training", "seeds"), ("held", "folds")]:
        assert (
            combine([dict(v, bad=v.get("bad", [])) for v in results[t].values()])
            == results[k]
        )
        assert (
            len(results[k]["counts"]) == 6
            and len(results[k]["max_abs"]) == 8
            and max(results[k]["max_abs"]) <= 1.0e-6
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for s in ["train_dir", "held_dir", "out"]:
        ap.add_argument(s, type=Path)
    opt = ap.parse_args()
    join(**vars(opt))
