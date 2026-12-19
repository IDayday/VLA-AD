"""Secondary, descriptive analysis of the public tables at 2764f87. CPU only."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "noisemap19-results" / "results"


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def count(x):
    assert abs(x - round(x)) < 1e-5, x
    return round(x)


def coverage():
    rows = read_csv("P1/P1.1/coverage_by_log.csv")
    # A paired resample of the same 156 source-log groups, including zero cells.
    weights = np.random.default_rng(2764).multinomial(156, np.ones(156) / 156, 20000)
    out = {}
    for bank in ("nav", "sta"):
        cells = np.zeros((2, 156, 4), dtype=np.int64)
        seen = set()
        for r in rows:
            if (r["tag"], r["K"], r["bank"]) != ("legacy", "4", bank):
                continue
            a, g = "AB".index(r["actor"]), int(r["group"])
            assert (a, g) not in seen and 0 <= g < 156
            seen.add((a, g))
            cells[a, g] = [int(r[k]) for k in ("n00", "n01", "n10", "n11")]
        n = cells.sum(2)
        assert np.array_equal(n[0], n[1])
        d = weights @ n[0]
        assert d.min() > 0
        out[bank] = dict(n=int(n[0].sum()), IL_C2_cells=cells.sum(1).tolist())
        for key, v in [("any", n - cells[:, :, 0]), ("both", cells[:, :, 3])]:
            diff = v[1] - v[0]
            ci = np.quantile((weights @ diff) / d, [0.025, 0.975])
            out[bank][key] = dict(IL_C2=v.sum(1).tolist(),
                                  delta_pp=round(100 * diff.sum() / n[0].sum(), 5),
                                  descriptive_95_pp=(100 * ci).round(5).tolist())
    return out


def discordance_bounds(hits, any_hit, stable, n):
    """Sharp bounds for observed disagreement of two distinct draws out of 16.

    For k successes there are k*(16-k) unordered discordant pairs. Its
    increment 15-2k decreases across both bins. To minimize, spend surplus
    on high k first and concentrate. To maximize, fill low k and balance.
    """
    assert 0 <= stable <= any_hit <= n and n > 0
    bins = [(any_hit - stable, 1, 11), (stable, 12, 16)]
    extra = hits - sum(m * lo for m, lo, hi in bins)
    assert 0 <= extra <= sum(m * (hi - lo) for m, lo, hi in bins)

    def pairs(k):
        return k * (16 - k)

    def extreme(maximize):
        left = extra
        total = 0
        for m, lo, hi in (bins if maximize else bins[::-1]):
            if m == 0:
                continue
            used = min(left, m * (hi - lo))
            left -= used
            if maximize:
                q, r = divmod(used, m)
                total += (m - r) * pairs(lo + q) + r * pairs(lo + q + 1)
            else:
                q, r = divmod(used, hi - lo)
                total += q * pairs(hi) + (m - q) * pairs(lo)
                total += pairs(lo + r) - pairs(lo)
        assert left == 0
        return total / (120 * n)
    return extreme(False), extreme(True)


def redraw(split):
    path = ROOT / "P2/P2.1" / split / "result.json"
    stats = json.loads(path.read_text())["statistics"]
    out = {}
    for arm in ("D0", "N0", "NS", "DS"):
        c = stats["redraw/" + arm]["all"]["S_counts"]
        hits, total, any_hit, stable, n = c
        assert total == 16 * n
        bounds = discordance_bounds(hits, any_hit, stable, n)
        out[arm] = dict(counts=c, percent=[round(100 * x, 5) for x in
                        (hits / total, any_hit / n, stable / n)],
                        discordance_percent=[round(100 * x, 5) for x in bounds])
    return out


def control(split):
    d = json.loads((ROOT / "P3/P3.1/study" / split / "result.json").read_text())
    n = 2 * sum(d["semantic_pairs_by_bank"]) * d["seeds"] * d["repeats"]
    out = dict(n=n)
    for p in d["points"]:
        if p["label"] == "explicit_valid" and p["gain"] in (0.5, 0.75, 1.0):
            raw, joint = [count(p[k] * n) for k in ("proxy", "S")]
            assert 0 <= joint <= raw <= n
            out[str(p["gain"])] = [raw, raw - joint, joint]
    out["change_075_to_1"] = [a - b for a, b in zip(out["1.0"], out["0.75"])]
    return out


def paired_lower_bound():
    # Each log reports sums of within-pair means over 2 directions, 3 seeds, 4 draws.
    rows = read_csv("P3/P3.1/study/test/by_log.csv")
    v = [[count(24 * (float(r["n"]) - float(r[k]))) for k in ("a_F", "b_F")]
         for r in rows]
    return dict(n=count(24 * sum(float(r["n"]) for r in rows)),
                failures=np.sum(v, axis=0).tolist(),
                min_discordant=sum(abs(a - b) for a, b in v))


def compute():
    return dict(source="2764f87c5a0456c00b0ab02ba33f372ddb79d16f",
                legacy_K4=coverage(),
                redraw_all_S={s: redraw(s) for s in ("full", "extra")},
                explicit_semantic={s: control(s) for s in ("test", "extra")},
                shared_R_low=paired_lower_bound())


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, ensure_ascii=False))
