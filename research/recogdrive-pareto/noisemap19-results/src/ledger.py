"""Public tables and consistency checks. Outputs retain aggregates only."""

from design import *


def ctrl_table():
    data = []
    metrics = []
    counts = []
    effects = []
    for key in ("cal", "test", "extra"):
        path = out3 / "study" / key
        summary = get(path / "result.json")
        for item in summary["points"]:
            label = item["label"]
            g = item["gain"]
            row = dict(sample=key, channel=label, g=g)
            basic = {
                k: v
                for k, v in item.items()
                if isinstance(v, (float, int)) and k != "gain"
            }
            data.append(dict(**row, **basic))
            if g in (0, 1) or [label, g] in [
                cmp[l]
                for cmp in get(out3 / "frozen_plus.json")["comparisons"].values()
                if cmp
                for l in ("a", "b")
            ]:
                metrics.append(dict(**row, **basic))
            table = item["near_pass_table"]
            n = sum(summary["pairs_by_bank"])
            assert sum(table) == n * 2 * 4 * (1 if label == "base" else 3)
            assert abs((table[1] + table[3]) / sum(table) - item["F"]) < 1e-9
            counts.append(
                dict(
                    **row,
                    pairs=n,
                    distinct=sum(summary["semantic_pairs_by_bank"]),
                    far_failed=table[0],
                    far_passed=table[1],
                    near_failed=table[2],
                    near_passed=table[3],
                )
            )
        for tag, items in summary["effects"].items():
            for k, (mean, lo, hi) in items.items():
                effects.append(
                    dict(sample=key, contrast=tag, metric=k, mean=mean, lo=lo, hi=hi)
                )
    for name, group in [
        ("metrics", metrics),
        ("counts", counts),
        ("paired_ci", effects),
        ("gain_curves", data),
    ]:
        csvout(out3 / (name + ".csv"), group)
    zeros = [get(f) for f in (out3 / "g0").glob("*.json")]
    assert len(zeros) == 16 and max(x["flips"] for x in zeros) == 0
    put(
        out3 / "checks.json",
        dict(
            g0=dict(
                frames=sum(x["n"] for x in zeros),
                max_score=max(x["score"] for x in zeros),
                max_position=max(x["point"] for x in zeros),
                flips=0,
            ),
            legacy=get(out3 / "old.json"),
            table_totals=len(counts),
        ),
    )
    put(out3 / "manifest.json", get(root / "plan.json"))


def ledger():
    costs = []
    check = {}
    for f in sorted({p.parent for p in root.rglob("cost??.json")}):
        rows = [get(p) for p in sorted(f.glob("cost??.json"))]
        n = len(rows)
        assert n == 16 or ("tiny" in str(f) and n == 4)
        costs.append(
            dict(
                stage=str(f.relative_to(root)),
                workers=n,
                frames=sum(x["frames"] for x in rows),
                plans=sum(x["plans"] for x in rows),
                checked=sum(x["checked"] for x in rows),
                old_path=sum(x["slow"] for x in rows),
                max_s=max(x["seconds"] for x in rows),
                mean_wait_s=np.mean([x["wait"] for x in rows]),
                max_mib=max(x["mib"] for x in rows),
                max_scalar_err=max(x["max_error"] for x in rows),
            )
        )
    for f in sorted({p.parent for p in root.rglob("confirm??.json")}):
        rec = [get(p) for p in f.glob("confirm??.json")]
        assert len(rec) == 16
        check[str(f.relative_to(root))] = dict(
            frames=sum(a["frames"] for a in rec),
            plans=sum(a["plans"] for a in rec),
            largest=np.max([x["max"] for x in rec], axis=0),
        )
    csvout(root / "resource.csv", costs)
    put(root / "recheck.json", check)
    print(
        len(costs),
        sum(x["plans"] for x in costs),
        sum(r["plans"] for r in check.values()),
    )


if __name__ == "__main__":
    ctrl_table()
    ledger()
