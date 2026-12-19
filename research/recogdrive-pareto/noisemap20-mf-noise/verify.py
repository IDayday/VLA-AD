"""Validate the cross-fitted aggregate tables. Does not require access to the training frames."""
import hashlib, json, math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def close(x, y):
    assert math.isclose(x, y, abs_tol=1.0e-11), (x, y)


def check():
    seen = set()
    for line in (root / "files.sha256").read_text().splitlines():
        h, s = line.split("  ", 1)
        assert s not in seen and not Path(s).is_absolute() and ".." not in Path(s).parts
        assert hashlib.sha256((root / s).read_bytes()).hexdigest() == h
        seen.add(s)
    assert seen == {
        str(f.relative_to(root))
        for f in root.rglob("*")
        if f.is_file() and f.name != "files.sha256" and "__pycache__" not in f.parts
    }
    d = json.loads((root / "summary.json").read_text())
    a, b = d["seeds"]
    assert [a["seed"], b["seed"]] == [19, 37]
    assert d["draws"] == sum(v["calls"] for v in [a, b]) == 819200
    assert d["train"] == 570 and d["logs"] == 81 and a["receipt"] != b["receipt"]
    for v in (a, b):
        assert (
            v["least"] > 0
            and v["least"] * 570 <= v["visits"] == 25600 <= v["most"] * 570
        )
        assert len(v["receipt"]) == 64 and v["calls"] == 16 * v["visits"]
    for tag, panel in d["results"].items():
        p = panel["pair"]
        for k, avg in p.items():
            close(avg, (a["moments"][tag][k] + b["moments"][tag][k]) / 2)
        assert 0 <= p["F_switch"] <= p["over02"] <= p["different"] <= 1
        assert 0 <= p["conditional_variance"] <= p["abs_diff"] / 2 <= 0.5
        assert 0 <= p["square_half"] <= 0.5 * (p["square_fixed"] + p["square_other"])
        g = panel["derivative"]
        close(
            g["joint"]["cross_square"],
            g["mean"]["cross_square"] + g["scale"]["cross_square"],
        )
        for v in g.values():
            for k, r in v["direction"].items():
                close(r["mean"], (r["from19"] + r["from37"]) / 2)
                assert 0 <= r["positive_logs"] <= 81 and math.isfinite(r["logs_mean"])
                assert len(r["by_class"]) == 8 and all(
                    math.isfinite(x) for x in r["by_class"]
                )
                if tag == "uniform":
                    close(r["mean"], mean(r["by_class"]))
    for typ, x in d["results"]["prior"]["derivative"].items():
        for k, v in x["direction"].items():
            assert (
                d["results"]["uniform"]["derivative"][typ]["direction"][k]["by_class"]
                == v["by_class"]
            )
    print(
        "PASS",
        len(seen),
        "files, 819200 archived training calls, paired moments, two cross-fit orders",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Require assertions")
    check()
