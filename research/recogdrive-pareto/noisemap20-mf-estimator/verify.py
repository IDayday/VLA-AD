"""Offline checks, including an exact independent enumeration without NumPy."""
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

    def close(a, b):
        assert math.isclose(a, b, abs_tol=1.0e-10), (a, b)

    d = read("summary")
    assert (d["steps"], d["seed"], d["reads"], d["slots"]) == (800, 19, 12800, 819200)
    assert len(set(d["files"])) == 32 and d["clipping"] is False
    assert d["check_counts"] == [60, 7, 2, 1964]
    assert d["errors"]["cpu_policy"] < 1e-7 and d["errors"]["cpu_gradient"] < 2.0e-9
    assert all(
        v == 0
        for k, v in d["errors"].items()
        if k not in ("cpu_policy", "cpu_gradient", "p_sums")
    )
    redo = read("rescoring")
    assert (redo["fallback_count"], redo["poses"]) == (2, 128)
    assert all(
        redo[k] == 0
        for k in (
            "max_score_abs",
            "max_used_score_error",
            "max_track_abs",
            "F_changes",
            "label_changes",
        )
    )
    a = d["updates"]
    for k, v in a["1-800"].items():
        for col, val in v.items():
            if "cos_" in col:
                continue
            close(
                val,
                sum(
                    a[name][k][col] * n
                    for name, n in [
                        ("1-50", 50),
                        ("51-200", 150),
                        ("201-400", 200),
                        ("401-800", 400),
                    ]
                )
                / 800,
            )
        assert v["updated_outside_20"] == 0 and v["cos_other_undefined"] == 0
        assert 1 <= v["ESS"] <= 16 and 0 <= v["match90"] <= 8
        if k in ("iid", "stratified"):
            close(v["raw_R"], v["iw_R"])
            close(v["ESS"], 16.0)
    import itertools

    f = read("finite")
    p = f["p"][0]
    r = f["reward"]
    K = f["k"]
    for name, result in f["arms"].items():
        q = {"iid": p, "mixture": p * 0.5 + 0.25, "balanced": 0.5, "stratified": p}[
            name
        ]
        slots = (
            [max(0, min(1, K * q - i)) for i in range(K)]
            if name in ("balanced", "stratified")
            else [q] * K
        )
        out = [0.0] * 4
        for event in itertools.product(range(4), repeat=K):
            z = [t // 2 for t in event]
            probability = math.prod(
                ((1 - slot) if j else slot) * 0.5 for slot, j in zip(slots, z)
            )
            R = [r[j][t % 2] for j, t in zip(z, event)]
            mean = sum(R) / K
            sd = math.sqrt(sum((v - mean) ** 2 for v in R) / K)
            for y, j in zip(R, z):
                psi = -p * (1 - p) / (1 - q) if j else p * (1 - p) / q
                for i, num in enumerate(
                    [
                        y - 0.7,
                        y - mean,
                        (y - mean) * K / (K - 1),
                        (y - mean) / (sd + 1e-4),
                    ]
                ):
                    out[i] += probability * psi * num / K
        for col, value in zip(["fixed", "centered", "loo", "normalized"], out):
            close(value, result[col])
        close(result["fixed"], f["exact"])
        close(result["centered"], result["predicted_centered"])
    print("OK: 819200 fresh slots, 128 replays, four exact baseline comparisons")


if __name__ == "__main__":
    check()
