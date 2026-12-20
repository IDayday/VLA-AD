"""Offline check of sample accounting, independent choices, internal splits and paired aggregates."""

import json
import hashlib
import math
from pathlib import Path

base = Path(__file__).resolve().parent


def read(file):
    return json.loads(
        (base / file).read_text(),
        parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)),
    )


def close(x, y, atol=1e-8):
    assert math.isfinite(x) and math.isfinite(y) and abs(x - y) < atol, (x, y)


def verify_digest():
    items = set()
    for row in (base / "files.sha256").read_text().splitlines():
        h, f = row.split("  ", 1)
        assert (
            f not in items and not Path(f).is_absolute() and ".." not in Path(f).parts
        )
        items.add(f)
        assert hashlib.sha256((base / f).read_bytes()).hexdigest() == h, f
    assert items == {
        str(f.relative_to(base))
        for f in base.rglob("*")
        if f.is_file() and f.name != "files.sha256" and "__pycache__" not in f.parts
    }
    return len(items)


def entry(a):
    for item in a.values():
        for key in ("estimate", "low", "high"):
            assert math.isfinite(item[key])
        assert item["low"] <= item["high"] and item["logs"] > 0
    if set(a) >= {"R", "FP", "F"}:
        close(
            12 * a["R"]["estimate"],
            7 * a["F"]["estimate"] + 5 * a["FP"]["estimate"],
            2e-6,
        )


def delta(d, left, right, key):
    z = d[key]
    entry(z)
    for name, v in z.items():
        close(v["estimate"], d[left][name]["estimate"] - d[right][name]["estimate"])


def paired(d):
    for k in d:
        if "_minus_" in k:
            a, b = k.split("_minus_")
            delta(d, a, b, k)


def inspect(e):
    paths = [Path(str(e)) / tag for tag in ("route-loss", "route-calibration", "value")]
    for name in ["D0-19", "high-D0-19", "D10-19"]:
        loss, cal = [read(path / (name + ".json")) for path in paths[:2]]
        assert cal["dev"] == 128 and cal["logs"] == 12 and cal["targets"] == 8192
        for regime, n in [("natural", 256), ("turn", 64)]:
            a, b = loss[regime], cal[regime]
            assert a["frames"] == b["frames"] == n
            c = a["counts"]
            assert 0 <= c["selected_fail"] <= n * 2
            assert c["other_available"] + c["none"] == c["selected_fail"]
            assert c["rescued"] + c["available_missed"] == c["other_available"]
            assert c["retry_frames"] + c["retry_both_keys"] == c["selected_fail"]
            assert all(sum(arr) == n for arr in b["counts"].values())
            for d in [a["control"], a["second_draw"], b["control"], b["rotation"]]:
                paired(d)
            for k in ("R", "F", "PDMS"):
                close(
                    a["control"]["observed"][k]["estimate"],
                    b["control"]["observed"][k]["estimate"],
                    1e-6,
                )
    hashes = set()
    dd = paths[-1]
    for setting in ["full", "high"]:
        fit = read(dd / (setting + "-fit.json"))
        assert fit["logs"] == [81, 20, 25] and fit["split"] == [6546, 1646, 512]
        assert (
            fit["training_calls"] == 8192 * 3 * 8
            and fit["training_frames"] == fit["other_calls"] == 8192
        )
        assert fit["observations"] == 1760 and [v["seed"] for v in fit["seeds"]] == [
            19,
            37,
            71,
        ]
        for spec in fit["seeds"]:
            best = min(spec["history"], key=lambda row: row["R"])
            assert spec["epoch"] == best["epoch"] and spec["mse"] == best["R"]
        for k in [
            "training_hash",
            "validation_hash",
            "labels",
            "predictions",
            "generator",
        ]:
            assert len(fit[k]) == 64
        hashes.add((fit["training_hash"], fit["validation_hash"]))
        v = read(dd / (setting + "-internal.json"))
        assert (
            v["max_identity_error"] < 1e-6
            and v["frames"] == 1646
            and v["total"] == 196608
            and v["logs"] == 20
        )
        for data in v["choices"].values():
            close(12 * data["R"], 7 * data["F"] + 5 * data["FP"], 1e-6)
            assert sum(data["selected"]) == 1646
        r0 = read(dd / (setting + "-results.json"))
        for tag in ["results", "progress"]:
            a = read(dd / (setting + "-" + tag + ".json"))
            assert a["epoch"] == e and a["setting"] == setting
            proof = a["proof"]
            assert proof["choices"] == 320 and proof["model_computations"] == 640
            assert (
                proof["max_prediction_delta"] < 1e-5
                and len(proof["new_score_sha"]) == 64
            )
            assert proof["max_plan_abs"] < 0.002
            # The cross-batch tolerance was not met for one full D0 progress value.
            audit = read(dd / "batch-width.json")[setting]
            assert audit["weights"] == fit["generator"] and audit["replayed"] == 640
            assert audit["single_calls"] == 320 and audit["wide_calls"] == 320 * 47
            cross = audit[tag]["original_mixed"]
            close(cross["abs_max"], proof["max_score_abs"], 1e-12)
            assert audit[tag]["source"] == proof["new_score_sha"]
            assert audit[tag]["original_pass"] == (proof["max_score_abs"] < 0.001)
            lost = cross["at_least_original_limit"]
            if setting == "full" and e == 100:
                assert not audit[tag]["original_pass"] and lost == [0, 0, 0, 1, 0, 0, 0]
                assert (
                    cross["maxima"][0] < 0.001
                    and cross["maxima"][3] == cross["abs_max"]
                )
                print(
                    "Recorded failure of original batch-1 versus batch-32 progress limit",
                    tag,
                    cross["abs_max"],
                )
            else:
                assert audit[tag]["original_pass"] and sum(lost) == 0
            for x in [audit["wide"], audit[tag]["direct"]]:
                assert x["max_plan_abs"] < 0.002 and x["abs_max"] < 0.001
                assert (
                    x["F_changes"]
                    == x["label_changes"]
                    == sum(x["at_least_original_limit"])
                    == 0
                )
            assert proof["F_differences"] == 0 and proof["label_differences"] == 0
            for regime, n, l in [("natural", 256, 13), ("turn", 64, 12)]:
                b = a[regime]
                assert b["frames"] == n and b["logs"] == l
                counts = b["counts"]
                assert sum(counts["readout"]) == sum(counts["observed"]) == n
                assert counts["rescued"] + counts["lost"] <= counts["switches"] <= n
                for panel in ["control", "rotation", "single"]:
                    results = b[panel]
                    delta(results, "readout", "observed", "change")
                    entry(results["observed"])
                    entry(results["readout"])
                    if panel != "single":
                        assert set(results["members"]) == {"19", "37", "71"}
                    assert r0[regime][panel]["observed"] == results["observed"]
    assert len(hashes) == 1
    return hashes.pop()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    n = verify_digest()
    e = sorted(int(t.name) for t in base.iterdir() if t.is_dir() and t.name.isdecimal())
    assert e and len(set(inspect(k) for k in e)) == 1
    print("PASS", n, "files and matched selector experiments", e)
