"""Public verification without data, credentials or external packages."""
import ast, json, hashlib
from pathlib import Path

root = Path(__file__).resolve().parent


def load(k):
    return json.loads((root / k).read_bytes())


def main():
    assert __debug__
    files = {}
    for line in (root / "files.sha256").read_text().splitlines():
        h, k = line.split("  ", 1)
        assert Path(k).name == k and k not in files
        assert hashlib.sha256((root / k).read_bytes()).hexdigest() == h
        files[k] = h
    assert set(files) == {
        p.name for p in root.iterdir() if p.is_file() and p.name != "files.sha256"
    }
    for p in root.glob("*.py"):
        ast.parse(p.read_bytes())
    d = load("summary.json")
    c = load("comparison.json")
    assert (
        d["schema"] == "navtrain-intent-8-v1"
        and len(d["names"]) == 8
        and len(d["continuous"]) == 10
    )
    assert d["private_files"] == 835 and len(d["private_digest"]) == 64
    v = d["sets"]
    b = d["folds"]
    assert (
        sum(r["frames"] for r in b.values()) == 103288
        and sum(r["logs"] for r in b.values()) == 162
    )

    def check(r, n):
        h = r["hist"]
        assert (
            sum(h) == n
            and len(h) == 9
            and h[0] + r["frames_with_label"] == n
            and sum(h[2:]) == r["multi"]
        )
        assert len(r["classes"]) == len(r["class_frames"]) == 8
        assert sum(r["classes"]) == r["labels"] <= r["records"]
        assert sum(r["class_frames"]) == sum(i * x for i, x in enumerate(h))
        assert all(0 <= k <= min(n, m) for m, k in zip(r["classes"], r["class_frames"]))

    for a in v.values():
        check(a, 103288)
    for k, t in [("strict", "map_strict"), ("execution", "execution")]:
        for split, r in b.items():
            check(r[k], r["frames"])
            x = c["execution" if k == "execution" else "strict_map"][split]
            assert x["cells"] == sum(r[k]["class_frames"])
            assert 0 <= x["frames_ge3"] <= x["cells_ge3"] <= x["cells"]
        assert all(
            sum(r[k]["classes"][i] for r in b.values()) == v[t]["classes"][i]
            for i in range(8)
        )
    assert all(v["map_strict"]["classes"][j] == 0 for j in [4, 6])
    assert (
        v["map_original"]["labels"] == 6279919
        and v["map_original"]["records"] == 6645885
    )
    assert (
        v["map_original"]["labels"]
        >= v["map_screened"]["labels"]
        >= v["map_strict"]["labels"]
    )
    assert v["targets32_shape"]["labels"] == 2608154
    for t in d["returns"].values():
        assert t["documented"] == sum(t["bits"][:2]) <= t["flagged"] <= t["total"]
        assert max(t["bits"]) <= t["flagged"] <= sum(t["bits"])
    assert d["returns"]["catalog"]["bits"][:2] == [147, 2293]
    a = d["integrity"]
    ref = a["references"]
    assert sum(ref[0]) == 2592449 and sum(ref[-1]) == v["execution"]["labels"]
    assert ref[-1][2:] == [0] * 4 and all(x >= y >= z >= w for x, y, z, w in zip(*ref))
    assert (
        a["pilot_frames"] == 1250
        and a["pilot_records"] == 18395
        and a["pilot_changes"] == 0
    )
    assert (
        max(a["pilot_max_error"], a["prior_max_error"]) < 1e-5
        and c["loader_checks"] == 768
    )
    for k, n, m in [
        ("map_vs_execution", c["overlap"], c["different"]),
        ("plan_vs_execution", v["execution"]["labels"], c["plan_changed"]),
    ]:
        matrix = c[k]
        assert len(matrix) == 8 and all(len(r) == 8 for r in matrix)
        assert (
            sum(map(sum, matrix)) == n and n - sum(matrix[i][i] for i in range(8)) == m
        )
    print(
        "OK",
        len(files),
        "hashes, 103288 scenes, 807 execution shards, split sums, returns and cross-view tables",
    )


if __name__ == "__main__":
    main()
