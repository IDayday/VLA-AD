"""Reconcile single-call learning curves, matched reset and independent repeated draws."""
from pathlib import Path
import hashlib, runpy, json, math
from statistics import mean, stdev

root = Path(__file__).resolve().parent
shared = runpy.run_path(str(root.parent / "mf-fixed/verify.py"))
ref = runpy.run_path(str(root / "code/reference_sum.py"))
arms = shared["arms"]
steps = shared["steps"]
close = shared["close"]


def read(k):
    return json.loads((root / (k + ".json")).read_text())


def verify_held(fold, route, n, lg):
    data = {
        k: read("-".join([fold, route, k]))
        for k in ["joint", "reset", "noise", "route", "total"]
    }
    sig = [read(k)[fold]["file"] for k in ["heldout", "reset"]] + [
        json.loads((root.parent / "mf-fixed/heldout.json").read_text())[fold]["file"]
    ]
    for name, z in data.items():
        assert z["held_checksums"] == sig
        assert z["frames"] == n and z["logs"] == lg and z["bootstrap"] == 10000
        assert (
            z["steps"] == steps
            and z["seeds"] == shared["seeds"]
            and list(z["arms"]) == arms
        )
        for a, row in z["arms"].items():
            for metric, values in row["log_equal"].items():
                other = z["arms"]["iid"]["log_equal"][metric]
                for j in range(6):
                    close(
                        values[j], mean(y[metric][j] for y in row["per_seed"].values())
                    )
                for label, point, control in [
                    ("last", values[-1], other[-1]),
                    ("area", shared["area"](values), shared["area"](other)),
                ]:
                    for suffix, v in [
                        ("", point),
                        ("_minus_initial", point - values[0]),
                        ("_minus_iid", point - control),
                    ]:
                        q = row[label + suffix][metric]
                        close(q["mean"], v)
                        assert q["low"] <= q["high"]
    for arm in arms:
        names = {k: v["arms"][arm]["log_equal"] for k, v in data.items()}
        for metric in names["joint"]:
            for j in range(6):
                q = {k: x[metric][j] for k, x in names.items()}
                close(q["joint"] - q["reset"], q["noise"])
                close(q["noise"] + q["route"], q["total"])
                if j == 0:
                    close(q["total"], 0.0, 1e-5)
        for q in names.values():
            for r, f, p in zip(q["R"], q["F"], q["FP"]):
                close(r * 12, f * 7 + p * 5, 2.0e-5)


def verify_keys(fold, route, n, logs):
    y = read(fold + "-" + route + "-means")
    assert (y["frames"], y["logs"], y["samples"], y["policy"]) == (n, logs, 32, route)
    for arm in arms:
        labels = ["joint", "reset", "fixed", "noise", "route", "total"]
        for k in labels:
            d = y[k]["arms"][arm]
            for metric, v in d["mean"].items():
                close(v["mean"], mean(d["seeds"][metric]))
                assert v["low"] <= v["high"]
                close(
                    d["minus_iid"][metric]["mean"],
                    v["mean"] - y[k]["arms"]["iid"]["mean"][metric]["mean"],
                )
            p = y[k]["per_key"][arm]
            a = p["values"]
            assert len(a) == 32 and sum(v > 0 for v in a) == p["positive"]
            close(mean(a), p["mean"])
            close(mean(a[:16]), p["first"])
            close(mean(a[16:]), p["second"])
            close(stdev(a), p["sd"])
            close(p["mean"], d["mean"]["R"]["mean"])
            close(
                d["mean"]["R"]["mean"] * 12,
                d["mean"]["F"]["mean"] * 7 + d["mean"]["FP"]["mean"] * 5,
                2.0e-5,
            )
        for metric in d["mean"]:
            joint, reset, fixed, noise, change, total = [
                y[k]["arms"][arm]["mean"][metric]["mean"] for k in labels
            ]
            close(joint - reset, noise)
            close(reset - fixed, change)
            close(total, noise + change)
        if route == "top1":
            v = read(fold + "-variation")["arms"][arm]
            t = v["average"]
            close(t["R"], y["noise"]["arms"][arm]["mean"]["R"]["mean"])
            close(t["F"], y["noise"]["arms"][arm]["mean"]["F"]["mean"])
            close(t["R"], t["gain_score"] - t["lost_score"] + t["common"])
            close(t["F"], t["gain_F"] - t["lost_F"])
            assert (
                v["min_leave_one"] <= t["R"] <= v["max_leave_one"]
                and 0 <= v["positive"] <= logs
            )


def verify():
    seen = {}
    for t in (root / "files.sha256").read_text().splitlines():
        h, s = t.split("  ", 1)
        assert not Path(s).is_absolute() and ".." not in Path(s).parts and s not in seen
        assert hashlib.sha256((root / s).read_bytes()).hexdigest() == h
        seen[s] = h
    assert set(seen) == {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    }
    train = read("training")
    shared["training"](train)
    assert (
        train["config"]["stream"] == 802203
        and max(read("math")["max_error"].values()) < 1.0e-8
    )
    for k in ["noise_policy.py", "train_joint.py", "check_gaussian.py"]:
        assert train["config"]["script"][k] == seen["code/" + k]
    r = read("reference")
    for variant in ["heldout", "reset"]:
        meta = read(variant)
        if variant == "reset":
            r.update(read("reference-reset"))
        ref["verify"](r, train, meta, root)
        assert r["held"]["calls"] == 61920 and r["training"]["calls"] == 4915200
        for fold in ["cal", "eval"]:
            m = meta[fold]
            assert m["single_max_abs"] < 0.001 and m["score_single_max_abs"] < 2.1e-6
            assert m["sources"]["mode"] == (
                "learned" if variant == "heldout" else "reset"
            )
            assert m["same_input_max_abs"][-1] == 0
    total = 0
    for fold, n, lg in [("cal", 167, 23), ("eval", 263, 41)]:
        checks = read(fold + "-reference")
        assert len(checks) == 13
        for k, x in checks.items():
            q = x["original"]
            assert x["calls"] == n * 256 == q["calls"] and x["file"] == q["file"]
            assert len(x["keys"]) == 32 and x["keys"] == list(range(805001, 805033))
            assert (
                max(q["max_abs"]) < 1.0e-6 and not any(q["counts"][1:]) and not q["bad"]
            )
            if k != "standard":
                total += x["calls"]
        for route in ["top1", "soft"]:
            verify_held(fold, route, n, lg)
            verify_keys(fold, route, n, lg)
    assert total == 1320960
    print("PASS joint", total, "additional 32-key rollouts", len(seen), "files")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
