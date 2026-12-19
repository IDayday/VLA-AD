"""Validate model identities, cohort accounting, key averaging and paired differences offline."""
import hashlib, json, math
from pathlib import Path

base = Path(__file__).resolve().parent
models = ["D0", "B", "D0hr", "D10", "D10hr", "V", "VR"]
extra = ["High", "FullR", "FullFP", "HighR", "HighFP"]
folds = dict(dev=128, dev_turn=64, natural=256, turn=64)


def manifest():
    files = set()
    for line in (base / "files.sha256").read_text().splitlines():
        digest, s = line.split("  ", 1)
        assert (
            s not in files and not Path(s).is_absolute() and ".." not in Path(s).parts
        )
        assert hashlib.sha256((base / s).read_bytes()).hexdigest() == digest
        files.add(s)
    assert files == {
        str(f.relative_to(base))
        for f in base.rglob("*")
        if f.is_file() and f.name != "files.sha256" and "__pycache__" not in f.parts
    }
    return len(files)


def close(a, b, tol=1.0e-7):
    assert math.isfinite(a) and math.isfinite(b) and abs(a - b) < tol, (a, b)


def val(v):
    assert len(v) == 3 and all(math.isfinite(a) for a in v) and v[1] <= v[2]
    return v[0]


def contrast(d, l, r):
    for k, row in d.items():
        if k in l and k in r:
            close(val(row), val(l[k]) - val(r[k]))
    if "lost_F" in d:
        close(val(d["gained_F"]) - val(d["lost_F"]), val(d["F"]))


def check_keys(items, b, expected):
    assert set(items) == set(b)
    for model, t in items.items():
        q = b[model]["level"]
        if model != "B":
            assert sum(t["requests"]) == expected and 0 <= t["changes"] <= expected
        a = t["pass_transitions"]
        assert sum(map(sum, a)) == expected * 4
        for k, values in t["values"].items():
            assert len(values) == 4 and all(-1e-8 <= v <= 1 + 1e-8 for v in values)
            if k in q:
                close(val(q[k]), sum(values) / 4)
        for u, v, w in zip(t["values"]["F"], t["values"]["R"], t["values"]["FP"]):
            close(12 * v, 7 * u + 5 * w, 2.0e-6)
        for u, v in zip(b[model]["pdms_by_key"], t["values"]["PDMS"]):
            close(u, v)
        assert val(q["pass90"]) + val(q["pass_below80"]) <= val(q["F"]) + 1e-8


def check_replayed(out, n):
    assert out["calls"] == n and out["max_abs"] < 1e-6
    assert all(v == 0 for k, v in out.items() if k.endswith("_changes"))


def inspect(epoch):
    def read(name):
        return json.loads((base / str(epoch) / (name + ".json")).read_text())

    main = read("one")
    assert main["baseline"] == "D0" and main["keys"] == [701, 709, 719, 727]
    assert list(main["checkpoint"]) == models
    assert len(set(main["checkpoint"].values())) == 7
    assert all(len(k) == 64 for k in main["checkpoint"].values())
    check_replayed(read("fresh-replay"), 14336)
    check_replayed(read("extended-replay"), 14336)
    assert read("extended-replay")["total_single"] == 24576
    for n in [16, 2048]:
        check_replayed(read("fit-replay")[str(n)], n * 16)
    for folder, expected in [("fresh", models), ("extended", models + extra)]:
        x = read(folder + "-checks")
        assert x["models"] == expected and x["single_calls"] == len(expected) * 512 * 4
        assert all(
            0 <= v["shared"] <= 512 and v["max_error"] < 0.00001
            for v in x["checks"].values()
        )
    for k in ["main", "extended"]:
        assert read(k + "-parity")["max_aggregate_deviation"] < 1e-6
    report = read("fold-check")
    assert (
        report["seed"] == 19
        and report["epoch"] == epoch
        and report["keys"] == [401, 402]
    )
    assert report["rows"] == 32768 and report["frames"] == 2048 == sum(
        q["test"] for q in report["folds"]
    )
    assert len(report["folds"]) == 5 and report["source"] == main["checkpoint"]["D0"]
    for arm in ["D0", "D10"]:
        swap = report["swaps"][arm]
        assert (
            len(swap["source"]["keys"]) == 6
            and swap["source"]["full_sha256"] == main["checkpoint"][arm]
        )
        assert swap["evaluation_sha256"] == main["checkpoint"][arm + "hr"]
        assert (
            swap["source"]["high_D0_sha256"] == read("additional-checkpoints")["High"]
        )
        for tag, v in read(arm + "-cache").items():
            assert v["controls"] == [91, 137] and v["frames"] == folds[tag]
            for k, row in v.items():
                if isinstance(row, dict) and "level" in row:
                    contrast(row["vs_native"], row["level"], v["native"])
                    close(
                        val(row["gained_F"]) - val(row["lost_F"]),
                        val(row["vs_native"]["F"]),
                    )
            for metric in ["PDMS", "R"]:
                r = [
                    v[name + "_" + metric]["level"][metric][0]
                    for name in [
                        "rotation8_to_controls",
                        "same_data_best_mean",
                        "same_data_best_each",
                    ]
                ]
                assert max(r[0], v["native"][metric][0]) <= r[1] + 1e-8 <= r[2] + 2e-8
    for which, label in [("PDMS", "V"), ("R", "VR")]:
        v = report["exact_check"][which]
        assert v["checkpoint_sha"] == main["checkpoint"][label]
        assert (
            v["ridge"] == 0.1
            and v["affine_max_error"] < 1e-5
            and len(v["changed"]) == 2
        )
        assert v["n"] == 2048 and v["draws"] == 2 and v["selection_seed"] == 1729
        s = report["objectives"][which]
        assert s["n_logs"] == sum(row["logs"] for row in report["folds"])
        assert s["order_correct"] <= s["order_trials"] <= 2048 * 28
        for k in ["native", "constant", "estimated"]:
            assert sum(s[k]["histogram"]) == 2048
        close(s["estimated"][which] + s["gap_to_in_sample_best"], s["mean_best"])
    for tag, n in folds.items():
        segment = main[tag]
        assert segment["scenes"] == n and segment["key_count"] == 4
        data = segment["models"]
        check_keys(read(tag + "-keys"), data, n)
        others = read(tag + "-additional")
        check_keys(read(tag + "-additional-keys"), others["vs_D0"], n)
        for k, row in {**data, **others["vs_D0"]}.items():
            for ref in ["D0", "B", "D10", "D0hr"]:
                if k == ref:
                    continue
                c = row["vs_first" if ref == "D0" else "vs_" + ref]
                contrast(c, row["level"], data[ref]["level"])
                if ref == "D0":
                    close(val(row["gained_F"]) - val(row["lost_F"]), val(c["F"]))
        if tag in ("natural", "turn"):
            d = read(tag + "-decomposition")
            assert d["frames"] == n and d["logs"] == segment["logs"]
            all_rows = {**data, **others["vs_D0"]}
            m = d["models"]
            assert set(m) == set(all_rows) - {"B"}
            for name, b in m.items():
                level = all_rows[name]["level"]
                v = b["level"]
                for key in ("R", "F"):
                    close(val(v["hit_" + key]) + val(v["miss_" + key]), val(level[key]))
                close(val(v["hit_F"]), val(level["feasible_hit"]))
                for key in ("hit_", "miss_"):
                    close(
                        12 * val(v[key + "R"]),
                        7 * val(v[key + "F"]) + 5 * val(v[key + "FP"]),
                        2e-6,
                    )
                assert 0 <= val(v["hit90"]) <= val(v["hit80"]) <= val(v["hit_F"]) + 1e-8
                c = b["requested_executed"]
                assert (
                    len(c) == 8
                    and all(len(r) == 8 for r in c)
                    and sum(map(sum, c)) == 4 * n
                )
                assert all(
                    0 <= q <= t for r, w in zip(c, b["passed"]) for t, q in zip(r, w)
                )
                for label, entry in b.items():
                    if label.startswith("vs_"):
                        other = label[3:]
                        contrast(entry, v, m[other]["level"])
                        close(
                            val(entry["switch_same"]) + val(entry["switch_different"]),
                            val(entry["switch"]),
                        )
                        if name in [
                            "D0",
                            "D0hr",
                            "V",
                            "VR",
                            "FullR",
                            "FullFP",
                        ] and other in ["D0", "D0hr", "V", "VR"]:
                            close(val(entry["unchanged_different"]), 0)
                        if name in ["D10", "D10hr"] and other == "D10":
                            close(val(entry["unchanged_different"]), 0)
        for k in ["HighR", "HighFP"]:
            v = others["vs_High"]["models"][k]
            contrast(
                v["vs_first"], v["level"], others["vs_High"]["models"]["High"]["level"]
            )
    print("PASS epoch", epoch, "paired single-plan tests and cache checks")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    n = manifest()
    epochs = sorted(
        int(p.name) for p in base.iterdir() if p.name.isdigit() and p.is_dir()
    )
    assert epochs
    for e in epochs:
        inspect(e)
    print(n, "files")
