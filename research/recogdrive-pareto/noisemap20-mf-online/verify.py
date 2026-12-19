"""Verify the published first 50 steps and interface checks without private data."""
import hashlib, json, math
from pathlib import Path

base = Path(__file__).resolve().parent


def read(k):
    return json.loads(
        (base / (k + ".json")).read_text(),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
    )


def check():
    seen = set()
    for line in (base / "files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert (
            name not in seen
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
        )
        seen.add(name)
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name
    assert seen == {
        str(p.relative_to(base))
        for p in base.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }

    data = read("summary")
    s = data["specification"]
    assert s["seeds"] == [19, 37, 71] and s["checkpoints"] == [
        0,
        50,
        200,
        400,
        800,
        1600,
    ]
    assert s["arms"] == ["iid", "stratified", "mixture", "balanced"]
    assert s["sampler"] == "fresh" and (
        s["batch"],
        s["group"],
        s["train"],
        s["steps"],
        s["baseline"],
        s["rate"],
    ) == (16, 16, 570, 1600, 0.7, 0.1)
    assert len(s["script"]) == 5
    for f, h in s["script"].items():
        assert hashlib.sha256((base / "code" / f).read_bytes()).hexdigest() == h
    assert s["context"] == data["context"]["train"]["file"]
    for f, n in zip(["train", "cal", "eval"], [570, 167, 263]):
        x = data["context"][f]
        assert x["scenes"] == x["top1_agree"] == n
        assert x["route_max_abs"] <= 2.4e-7
        assert x["revision"] == "738ac91138bf033e0a7de312310fd1f1d946478b"
        assert (
            x["checkpoint"]
            == "0d780bdf95253e08ad2a0048bcdfe984108f048a60961f9c1cc21dca1844becc"
        )
        assert x["official"][0]["official_base_max_abs"] == 0
        assert x["official"][0]["single_vs_pool_max_abs"] < 2.0e-5
        assert all(v["cached_vs_production"] == 0 for v in x["official"])
    assert data["score"]["sha"] == data["benchmark"]["meta"]["sha"]
    w = data["benchmark"]["windows"]
    assert [r["n"] for r in w] == [64] * 6 + [128] * 6 and sum(
        r["n"] * 16 for r in w
    ) == 18432
    assert max(r["err"] for r in w) == 0
    assert max(max(a) for a in data["math"].values()) < 1.0e-12
    test = data["probe"]
    assert (test["seed"], test["step"], test["slots"]) == (10007, 4, 4096)
    assert len(data["trained_seed19_first50"]) == 2
    for i, t in enumerate(data["trained_seed19_first50"]):
        assert (t["seed"], t["first"], t["last"]) == (19, 1 + 25 * i, 25 * (i + 1))
        assert (
            t["raw_queries"]
            == t["score_rows"]
            == 25 * s["batch"] * s["group"] * len(s["arms"])
        )
        assert t["scalar_max_abs"] == 0 and len(t["file"]) == 64 and t["seconds"] > 0
        assert t["checks"][2] == 1 - i
        assert all(max(row[1:]) < 0.001 for row in t["generator_replay"])
    r = data["rescoring"]
    assert (
        r["poses"] == 1024
        and r["checked"] == 16
        and r["fallback_count"] == 1
        and r["split_prefix"]
    )
    assert all(
        r[k] == 0
        for k in [
            "max_score_abs",
            "max_track_abs",
            "max_used_score_error",
            "max_group_abs",
            "label_changes",
            "F_changes",
        ]
    )
    print(
        "OK: 1000 contexts, 18432 bank checks, 4096 pilot, 51200 fresh train slots, 1024 rescored"
    )


if __name__ == "__main__":
    check()
