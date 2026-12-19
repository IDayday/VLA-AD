"""Reconcile public aggregate contrasts, identities and unchanged checkpoints."""
from pathlib import Path
import json, math, hashlib

root = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def close(a, b):
    assert math.isclose(a, b, abs_tol=1e-7), (a, b)


def verify(p):
    x = read(p / "panel.json")
    y = read(p / "by-key.json")
    assert x["epoch"] == int(p.name)
    assert x["keys"] == [829, 839] and len(y) == 2
    n = 992
    assert x["frames"] == n and x["logs"] == 31
    prior = x["training_prior"]
    for k in ["full", "high"]:
        assert len(prior[k]) == 8 and min(prior[k]) > 0
        close(sum(prior[k]), 1)
    for a, b, r in zip(prior["full"], prior["high"], prior["log_offset"]):
        close(math.log(b / a), r)
    assert x["replay"]["calls"] == n * 2 * 12 and x["replay"]["max_abs"] < 1.0e-6
    assert all(v == 0 for k, v in x["replay"].items() if k.endswith("_changes"))
    assert len(x["checks"]) == 13 and all(
        0 <= q["frames"] <= n and q["max_error"] < 1.0e-5 for q in x["checks"].values()
    )
    checked = x["checkpoint"]
    assert len(set(checked.values())) == 10 and len(checked) == 12
    for name in ["D0", "D10"]:
        assert checked[name] == checked[name + "freq"]
    assert set(checked) == set(x["names"])
    s = x["summary"]
    assert s["logs"] == 31 and s["scenes"] == n and s["key_count"] == 2
    data = s["models"]

    def contrast(k, b, row):
        v = row["vs_first"]
        for q, c in v.items():
            if q in data[b]["level"]:
                close(c[0], data[k]["level"][q][0] - data[b]["level"][q][0])
        close(v["F"][0], row["gained_F"][0] - row["lost_F"][0])

    for k, r in data.items():
        d = r["level"]
        for q, v in d.items():
            assert all(0 <= t <= 1 + 1.0e-8 for t in v)
            close(v[0], sum(y[j][k][q][0] for j in y) / 2)
        assert d["pass90"][0] <= d["F"][0] + 1.0e-8 and d["R"][0] <= d["F"][0] + 1.0e-8
        assert ("hit" not in d) == (k in ["B", "A", "IL"])
        if k != "D0":
            contrast(k, "D0", r)
        for b in ["B", "D10", "D0hr"]:
            if b == k:
                continue
            c = r["vs_" + b]
            contrast(k, b, dict(vs_first=c, gained_F=c["gained_F"], lost_F=c["lost_F"]))
    for b, models in x["extra"].items():
        for k, c in models.items():
            contrast(k, b, c)
    panel = root.parent / "p1-value" / p.name
    if (panel / "one.json").is_file():
        for k, h in read(panel / "one.json")["checkpoint"].items():
            assert checked[k] == h
        assert checked["High"] == read(panel / "additional-checkpoints.json")["High"]
    for add, count, sets in [
        ("four-keys", 4096, ["D0freq", "D10freq"]),
        ("larger", 7936, ["FullR", "FullFP", "HighR", "HighFP"]),
    ]:
        if not (p / (add + ".json")).exists():
            continue
        d = read(p / (add + ".json"))
        assert d["epoch"] == x["epoch"] and d["replay"]["calls"] == count
        assert d["replay"]["max_abs"] <= 1e-6
        assert not any(v for k, v in d["replay"].items() if k.endswith("_changes"))
        assert set(d["checks"]) == set(sets)
        for tag, r in d["checks"].items():
            assert 0 < r["same"] <= (512 if add == "four-keys" else n)
            assert r["max_error"] < 1e-5
            expected = (
                "High"
                if tag.startswith("High")
                else "D10"
                if tag == "D10freq"
                else "D0"
            )
            assert r["checkpoint"] == checked[expected]
        if add == "four-keys":
            assert d["keys"] == [701, 709, 719, 727] and len(d["offset"]) == 8
            for v, w in zip(d["offset"], prior["log_offset"]):
                close(v, w)
            old = read(panel / "one.json")
            for fold, size in [
                ("dev", 128),
                ("natural", 256),
                ("dev_turn", 64),
                ("turn", 64),
            ]:
                assert d[fold]["scenes"] == size and d[fold]["key_count"] == 4
                for tag in sets:
                    item = d[fold]["models"][tag]
                    initial = tag[:-4]
                    for metric, z in item["level"].items():
                        base = old[fold]["models"][initial]["level"][metric][0]
                        close(
                            z[0] - base,
                            item["vs_first" if initial == "D0" else "vs_D10"][metric][
                                0
                            ],
                        )
                        donor = old[fold]["models"][initial + "hr"]["level"][metric][0]
                        close(donor - z[0], item["hr_minus_freq"][metric][0])
        else:
            assert d["keys"] == x["keys"]
            for base, block in d["comparisons"].items():
                assert (
                    block["logs"] == 31
                    and block["scenes"] == n
                    and block["key_count"] == 2
                )
                assert block["models"][base]["level"] == data[base]["level"]
                for tag in sets:
                    row = block["models"][tag]
                    assert (
                        row["level"] == d["comparisons"]["D0"]["models"][tag]["level"]
                    )
                    for metric, c in row["vs_first"].items():
                        close(
                            c[0],
                            row["level"][metric][0] - data[base]["level"][metric][0],
                        )
                    close(
                        row["vs_first"]["F"][0], row["gained_F"][0] - row["lost_F"][0]
                    )
    print("PASS", x["epoch"], n, "frames", len(data), "models")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    manifest = {
        k: v
        for v, k in [
            q.split("  ") for q in (root / "files.sha256").read_text().splitlines()
        ]
    }
    assert {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    } == set(manifest)
    for key, h in manifest.items():
        assert hashlib.sha256((root / key).read_bytes()).hexdigest() == h
    folders = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    assert folders
    for p in sorted(folders):
        verify(p)
