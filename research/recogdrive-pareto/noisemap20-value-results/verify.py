"""Offline archive integrity, signed contrasts and inference-budget checks."""
from pathlib import Path
from hashlib import sha256
import csv, json, math, re

root = Path(__file__).resolve().parent


def get(name):
    return json.loads((root / "data" / f"{name}.json").read_text())


def near(x, y):
    assert math.isclose(x, y, abs_tol=1e-7), (x, y)


def passes(x):
    return x["S"][1] > 0 and x["F"][1] >= -1 and x["W"][1] >= -1 and x["WS"][1] >= -0.5


def main():
    listed = {}
    for line in (root / "files.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        assert path not in listed
        listed[path] = h
    files = {
        str(f.relative_to(root)): sha256(f.read_bytes()).hexdigest()
        for f in root.rglob("*")
        if f.is_file() and "__pycache__" not in str(f) and f.name != "files.sha256"
    }
    assert listed == files
    for f in root.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", f.read_text()):
            if not link.startswith("https:"):
                assert (f.parent / link.split("#")[0]).exists(), link
    rec = get("retention")
    for n in ["256", "992"]:
        for k, d in rec[n].items():
            for cell, a in d.items():
                t = a["counts"]
                joint = a["log_equal_mass"]
                assert len(t) == len(joint) == 4
                assert t[3][3] == a["retained"] and sum(t[3][:3]) == a["lost"]
                assert sum(row[3] for row in t[:3]) == a["gained"]
                near(sum(map(sum, joint)), 1)
                near(joint[3][3] / sum(joint[3]), a["retention_log_equal_ratio"])
        assert get("refit")[n]["refit"].keys() == {"FullFP", "H3"}
    q = rec["992"]["G2-G0"]["requested8_90"]["counts"]
    assert (
        sum(q[3]) == 3049
        and sum(r[3] for r in q) == 3105
        and q[3] == [202, 75, 9, 2763]
    )
    dose = get("dose")
    assert [dose["arms"][k]["changed"] for k in ("repair", "refresh", "matched")] == [
        9474,
        84417,
        9474,
    ]
    assert get("continuations")["compared_steps"] > 0
    assert get("oof")["rows"] == 6546
    fit = get("fitting")
    assert (
        fit["matched"]["step"] == 133000
        and fit["matched"]["frozen"] == fit["full"]["generator"]
    )
    for tag in ("full", "neg", "high"):
        u = fit[tag]
        assert (
            u["split"] == [6546, 1646, 512]
            and u["calls"] == 196608
            and u["solo"] == 8192
        )
        assert (
            len(u["seeds"]) == 3 and u["training_hash"] == fit["full"]["training_hash"]
        )
    lock = get("lock")
    assert fit["locked"] == sha256((root / "data/lock.json").read_bytes()).hexdigest()
    for name, r in lock["grid"].items():
        assert len(r["points"]) == (3 if name in ("V1", "V2") else 18)
        for a in r["points"]:
            assert a["passes"] == passes(a["delta"])
        assert r["chosen"] == max(
            (p for p in r["points"] if p["passes"]),
            key=lambda x: (x["delta"]["S"][0], -x["count"]),
            default=None,
        )
    for report in ["single", "robust"]:
        doc = get(report)
        for pair, d in doc["comparisons"].items():
            u, v = pair.split("-")
            for k, a in d["delta"].items():
                near(a[0], doc["levels"][u][k][0] - doc["levels"][v][k][0])
            if "protection" in d:
                assert passes(d["delta"]) == d["protection"]
                near(
                    sum(
                        d["events"]["mass_" + k][0]
                        for k in ["kept", "failed", "lost", "gained"]
                    ),
                    100,
                )
        assert (
            doc["comparisons"]["V3-D0"]["protection"]
            and not doc["comparisons"]["V3-H2"]["protection"]
        )
    for tag in ["D0", "neg", "High", "MF"]:
        doc = get(tag + "-discovery")
        assert doc["frames"] == (263 if tag == "MF" else 256)
        for name, p in doc.get("panels", {"mf": doc}).items():
            for size in ["8", "16", "32"]:
                g = p[size]["guided"]
                for method, v in p[size].items():
                    if method == "deltas":
                        continue
                    seq = v["first_cdf"]
                    assert len(seq) == int(size) and all(
                        a <= b + 1e-9 for a, b in zip(seq, seq[1:])
                    )
                    near(seq[-1], v["first_rate"][0])
                    if size == "8":
                        assert "gain_R" not in v
                        continue
                    near(v["gain_R"][0] + v["regret"][0], v["discovery"][0])
                    if method != "guided":
                        near(
                            p[size]["deltas"][method]["gain_R"][0],
                            g["gain_R"][0] - v["gain_R"][0],
                        )
    for name, v in get("interaction").items():
        a, b = [
            get(k + "-discovery")["panels"]["D0"]["16"][name] for k in ("D0", "neg")
        ]
        for m, t in v.items():
            near(t[0], a[m][0] - b[m][0])
    for name in ("single", "acquisition"):
        with (root / "data" / (name + ".csv")).open() as f:
            for row in csv.DictReader(f):
                assert all(
                    math.isfinite(float(row[k])) for k in ("mean", "low", "high")
                )
    for f in (root / "code").glob("*.py"):
        compile(f.read_text(), str(f), "exec")
    print(
        "PASS",
        len(files),
        "files, paired retention, split, grid, single plan and acquisition",
    )


if __name__ == "__main__":
    main()
