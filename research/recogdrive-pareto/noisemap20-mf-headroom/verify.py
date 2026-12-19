"""Check released paired-key diagnostics and subgroup accounting on a clean host."""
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
        assert math.isclose(a, b, abs_tol=1e-10), (a, b)

    data = read("summary")
    assert data["training"] == 570 and data["count"] == 143
    close(data["threshold"], 0.6728697866201401)
    for fold, n, k in [("cal", 167, 42), ("eval", 263, 64)]:
        d = data[fold]
        a, l, r = (d[i] for i in ["natural", "lower", "rest"])
        assert a["frames"] == n and l["frames"] == k and r["frames"] == n - k

        def compare(v, x, y):
            if isinstance(v, list):
                for j in range(len(v)):
                    compare(v[j], x[j], y[j])
            elif isinstance(v, dict):
                for key in v:
                    compare(v[key], x[key], y[key])
            else:
                assert v == x + y

        for key in [
            "empty",
            "room",
            "saturated",
            "strict_each_key",
            "full_pool_counts",
        ]:
            compare(a[key], l[key], r[key])
        for arm, v in a["arms"].items():
            compare(v["counts"], l["arms"][arm]["counts"], r["arms"][arm]["counts"])
        for y in (a, l, r):
            assert y["frames"] == y["empty"] + y["room"] + y["saturated"]
            assert y["full_pool_counts"]["strict_upper"] <= min(y["strict_each_key"])
            for arm, info in y["arms"].items():
                k = info["counts"]["strict_repeat"]
                assert k <= y["full_pool_counts"]["strict_upper"] and k <= min(
                    info["counts"]["strict_02"]
                )
                if arm != "top1":
                    for key, q in y["versus_top1"][arm].items():
                        close(
                            q["mean"],
                            info["values"][key]["mean"]
                            - y["arms"]["top1"]["values"][key]["mean"],
                        )
            m = {key: v["mean"] for key, v in y["chosen_by_other_key"].items()}
            close(m["delta"], m["other_key"] - m["top1"])
            close(m["delta"], m["delta_F"] - m["delta_F_shortfall"])
            close(m["delta_NC"], m["other_NC"] - m["top1_NC"])
            close(m["top1_F"], y["arms"]["top1"]["values"]["F"]["mean"])
            assert m["self_selected"] + 1e-9 >= max(m["other_key"], m["top1"])
        assert l["full_pool_counts"]["strict_upper"] == 0
    assert data["eval"]["natural"]["full_pool_counts"] == dict(
        known_improvement=3, strict_upper=1, rescue=0
    )
    print(
        "OK: trained cutoff, 167/263, all arm keys, full-pool limits and paired score identities"
    )


if __name__ == "__main__":
    check()
