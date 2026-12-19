"""Offline verification of the anonymous package, no weights or external imports."""
from pathlib import Path
import ast, csv, hashlib, json, math
from statistics import mean
from xml.etree import ElementTree

assert __debug__
root = Path(__file__).resolve().parent


def read(f):
    return json.loads((root / f).read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(n):
    with (root / n).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10), (a, b)


def by(rows, **filters):
    (a,) = [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]
    return a


def file_checks():
    h = {}
    for s in (root / "files.sha256").read_text().splitlines():
        digest, k = s.split("  ", 1)
        assert (
            k not in h
            and not k.startswith("/")
            and ".." not in k
            and sha(root / k) == digest
        ), k
        h[k] = digest
    assert set(h) == {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p.name != "files.sha256"
        and "__pycache__" not in p.parts
        and not p.name.startswith(".")
    }
    for p in root.rglob("*.py"):
        ast.parse(p.read_bytes())
    for p in root.glob("*.svg"):
        ElementTree.parse(p)
    return len(h)


arms = ["c2", "gt", "multi", "intent", "prior", "joint", "balanced"]
pilot = "mf8-pilot"
repeat = ["mf8-repeat-" + str(i) for i in [19, 37, 71]]
alt = "mf8-repeat-19-key137"


def check_run(name, n):
    c = read(name + "/options.json")
    check = read(name + "/checks.json")
    assert c["batch"] == 4 and c["epochs"] == (2 if n == 4 else 8) and c["budgets"]
    assert c["lr"] == 0.001 and c["beta"] == 0.65 and c["dropout"] == 0.1
    assert (
        check["grad_norm"] > 0 and check["draws"] == 6 and check["parameters"] == 25536
    )
    assert (
        check["replay_max_error"] <= 1e-5 and check["source_repeat_max_error"] <= 1e-5
    )
    info = read(name + "/counts.json")
    train = info["train"]["frames"]
    assert train == (16 if n == 4 else 718)
    assert info["evaluation"]["frames"] == n
    assert sum(info["evaluation"]["frames_by_number_of_labels"]) == n
    weights = read(name + "/weights.json")
    if n != 4:
        assert not any(info["identity_fallback"]) and c["arms"].split(",") == arms
    for a in c["arms"].split(","):
        d = name + "/" + a
        x = read(d + "/summary.json")
        assert x["total_s"] >= x["train_s"] >= 0
        assert x["updates"] == (0 if a == "c2" else (8 if n == 4 else 1440))
        if a != "c2":
            rows = [
                json.loads(s)
                for s in (root / d / "learning.jsonl").read_text().splitlines()
            ]
            assert len(rows) == c["epochs"]
            for j, r in enumerate(rows, 1):
                assert r["epoch"] == j and r["updates"] == j * math.ceil(train / 4)
                assert (
                    math.isfinite(r["loss"]) and sum(r["exposure_null_then_8"]) == train
                )
                assert r["exposure_null_then_8"][0] == (
                    train
                    if a == "gt"
                    else info["train"]["frames_by_number_of_labels"][0]
                )
            for j in [1, 2] if n == 4 else [1, 4, 8]:
                assert len(weights[f"{a}/adapter-{j}.pt"]) == 64
        assert x["metrics"]["all"]["n"] == n
        for layer, z in x["metrics"].items():
            assert (
                z["single_PDMS"]["frames"] == z["n"]
                and z["single_F"]["frames"] == z["n"]
            )
            assert (
                z["single_NC"]["frames"] == z["n"]
                and z["hit"]["frames"] >= z["pair"]["frames"]
            )
            if a in ("c2", "multi", "gt") and z["pair"]["frames"]:
                close(z["pair"]["mean"], 0)
            assert all(len(r) == 9 and sum(r) == z["n"] for r in z["controlled_matrix"])
            assert sum(r[8] for r in z["witness_matrix"]) <= sum(
                r[8] for r in z["controlled_matrix"]
            )
            for v, w in zip(z["witness_matrix"], z["controlled_matrix"]):
                assert all(0 <= i <= j for i, j in zip(v, w))
            if layer == "all":
                hist = info["evaluation"]["frames_by_number_of_labels"]
                assert z["hit"]["frames"] == n - hist[0] and z["pair"]["frames"] == sum(
                    hist[2:]
                )
                assert sum(map(sum, z["witness_matrix"])) == sum(
                    j * h for j, h in enumerate(hist)
                )
    return len(c["arms"].split(",")) * n * 57


def paired(name, dirs):
    p = read("mf8-" + name + "-paired.json")
    assert p["seeds"] == [read(d + "/options.json")["seed"] for d in dirs]
    m = {
        (d, a): read(d + "/" + a + "/summary.json")["metrics"]["natural"]
        for d in dirs
        for a in arms
    }
    assert len(p["contrasts"]) == 8 and len(p["allocation"]) == 14
    for label, contrasts in {**p["contrasts"], **p["allocation"]}.items():
        if "-uniform-minus-" in label:
            a, v = label.split("-uniform-minus-")
            b = a
            left = "uniform_"
            right = v + "_"
        else:
            a, b = label.split("-")
            left = right = ""
        for key, row in contrasts.items():
            assert len(row["by_seed"]) == len(dirs)
            for d, u in zip(dirs, row["by_seed"]):
                x, y = m[d, a][left + key], m[d, b][right + key]
                assert (
                    x["frames"] == y["frames"] == row["frames"]
                    and x["logs"] == y["logs"] == row["logs"]
                )
                close(x["mean"] - y["mean"], u)
            close(row["mean"], mean(row["by_seed"]))
            assert row["interval"][0] <= row["interval"][1]


def check_public():
    man = read("manifest.json")
    assert man["decision_sha256"] == sha(root / "decision.md")
    kit = root.parent / "noisemap19-intent-learning"
    if kit.is_dir() and (kit / "train8.py").exists():
        for f, h in man["input_files"].items():
            assert sha(kit / f) == h
    assert read("mf8-counts.json") == read(pilot + "/counts.json")
    total = check_run("mf8-smoke", 4) + check_run(pilot, 210)
    for d in [*repeat, alt]:
        total += check_run(d, 322)
    assert (
        read(alt + "/weights.json")
        == read(repeat[0] + "/weights.json")
        == read(pilot + "/weights.json")
    )
    for a in arms[1:]:
        hashes = [sha(root / d / a / "learning.jsonl") for d in (pilot, repeat[0], alt)]
        assert len(set(hashes)) == 1
    for name, paths in [("pilot", [pilot]), ("repeat", repeat), ("stability", [alt])]:
        paired(name, paths)
    for s, n in [("train", 718), ("cal", 210), ("eval", 322)]:
        x = read(s + "-archive.json")
        assert x["all"]["frames"] == n
        assert x["natural"]["frames"] + x["turn_only"]["frames"] == n
        for v in x.values():
            assert sum(v["hist"]) == v["frames"]
            assert sum(v["classes"]) == sum(j * u for j, u in enumerate(v["hist"]))
            assert sum(t["kept"]["total"] for t in v["sources"].values()) == v["plans"]
    cal = read("calibration.json")
    assert sum(f["held"] for f in cal["folds"]) == 718
    assert all(sum(c["counts"]) == 718 and min(c["counts"]) >= 50 for c in cal["model"])
    assert sum(c["requests"] for c in cal["folds"]) == 718 * 24
    for b in read("marginal.json")["table"]:
        close(sum(b["marginal"]), b["counts"][-1] / b["n"])
        assert b["n"] >= 50 and b["marginal"] == sorted(b["marginal"], reverse=True)
    p2 = read("p2_checks.json")
    assert sum(f["requests"] for f in p2["cost"]) == 322 * 144
    assert all(
        max(a["trace_error"]) < 1e-5 and a["prob_error"] < 1e-6 for a in p2["audit"]
    )
    assert total + 718 * 24 + 224 + 322 * 144 == man["total_eval"] == 662438
    for r in table("corridors.csv"):
        assert sum(int(r[i]) for i in ["same", "changed", "unknown"]) == int(r["n"])
    entries = table("p2_allocations.csv")
    for layer in ["natural", "turn_only"]:
        for arm in [
            "uniform",
            "top3",
            "singleclass",
            "empirical",
            "cover",
            "privileged",
        ]:

            def val(k):
                return float(
                    by(entries, layer=layer, arm=arm, key="mean", metric=k)["mean"]
                )

            close(
                sum(
                    val(k)
                    for k in [
                        "empty",
                        "rescue",
                        "same_only_improved",
                        "novel_improved",
                        "flat",
                    ]
                ),
                1,
            )
            assert val("strict_both") <= val("strict2") <= val("strict1")
    for r in table("same_weights_two_keys.csv"):
        assert (
            int(r["both"])
            <= min(int(r["hits91"]), int(r["hits137"]))
            <= int(r["requests"])
        )
    return total


if __name__ == "__main__":
    count = file_checks()
    requests = check_public()
    print(
        "Verified",
        count,
        "file hashes,",
        requests,
        "core evaluation requests, 3 paired training seeds, the independent key and P2 controls.",
    )
