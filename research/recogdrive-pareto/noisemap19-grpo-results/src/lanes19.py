from blocks19 import *
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "behavior19"))
from stats19b import values

out = W / "exports"
out.mkdir(exist_ok=True)


def compress(ls, rule):
    # A transparent heuristic ordering, not official EPDMS.
    order = sorted(
        range(len(ls)), key=lambda i: -np.dot(ls[i]["raw"], [0, 0, 0, 0, 5, 0, 2, 2])
    )
    if rule == "all":
        return ls
    if rule == "score":
        return [ls[i] for i in order[:8]]
    if not order:
        return []
    p = np.array([l["plan"] for l in ls])[:, :, :2]
    d = np.linalg.norm(p[None] - p[:, None], axis=-1).max(-1)
    take = []
    if rule == "branch":
        for k in [
            "stay",
            "change_left",
            "change_right",
            "return_left",
            "return_right",
            "offset",
            "offset_touch",
        ]:
            idx = [i for i in order if ls[i]["mode"] == k]
            if idx:
                take.append(idx[0])
    while len(take) < 8:
        cand = [i for i in order if not take or d[i, take].min() >= 0.25]
        if not cand:
            break
        if rule == "branch":

            def rank(i):
                k = ls[i]["mode"]

                def coord(l):
                    return 0.1 * l["entry"] if "entry" in l else l["s4"]

                return min(
                    abs(coord(ls[i]) - coord(ls[j]))
                    / (0.1 if "entry" in ls[i] else 0.4)
                    for j in take
                    if ls[j]["mode"] == k
                )

            take.append(max(cand, key=rank))
        else:
            take.append(cand[0])
    return [ls[i] for i in take]


def stat(ls):
    cn = Counter(values([l["mode"] for l in ls]))
    for mode in ["stay", "change_left", "change_right"]:
        sub = [l for l in ls if l["mode"] == mode]
        cn[mode] = int(bool(sub))
        if mode != "stay":
            ticks = set(l["entry"] for l in sub)
            cn["directions"] += bool(sub)
            cn["two_times"] += len(ticks) >= 2
            cn["interior"] += len(ticks) >= 3
    cn["branches"] = cn["directions"] + cn["stay"]
    cn["slots"] = len(ls)
    cn["touch"] = sum(l["mode"] == "offset_touch" for l in ls)
    cn["conditional"] = sum(l["grade"] == "conditional" for l in ls)
    for l in ls:
        assert (l["grade"] == "strict" and l["wall"] is None) or (
            l["grade"] == "conditional" and l["btype"] == 0
        )
    return cn


if __name__ == "__main__":
    data = get(W / "merged.json")
    assert len(data) == 275 and len(set(x["log"] for x in data)) == 169
    results = []
    totals = []
    orig = {}
    for name, ix in [("coarse", [0]), ("light", [1]), ("union", [0, 1]), ("full", [2])]:
        lists = [[l for l in r["labels"] if set(l["banks"]) & set(ix)] for r in data]
        orig[name] = np.array([stat(ls)["keep_switch"] for ls in lists], int)
        for layer in ["mixed", "strict", "conditional", "verified_change"]:
            src = [
                [l for l in ls if layer == "mixed" or l["grade"] == layer]
                for ls in lists
            ]
            for rule in ["all", "score", "physical", "branch"]:
                start = time.perf_counter()
                c = Counter()
                for ls in src:
                    a = stat(ls)
                    b = stat(compress(ls, rule))
                    c.update(b)
                    c["lost_stay"] += a["stay"] - b["stay"]
                    c["lost_pair"] += a["keep_switch"] - b["keep_switch"]
                    c["lost_branch"] += a["branches"] - b["branches"]
                row = dict(
                    bank=name,
                    layer=layer,
                    rule=rule,
                    frames=len(data),
                    generated=sum(sum(r["counts"][j] for j in ix) for r in data),
                    seconds=time.perf_counter() - start,
                    **c
                )
                results.append(row)
                if rule == "all":
                    totals.append(row)
                if layer == "mixed":
                    print(
                        name,
                        rule,
                        c["keep_switch"],
                        c["three"],
                        c["lost_stay"],
                        c["branches"],
                        c["slots"],
                        c["two_times"],
                        c["interior"],
                    )
    a, b = orig["coarse"], orig["light"]
    assert (a.sum(), b.sum(), orig["full"].sum()) == (93, 127, 136)
    assert np.all(orig["union"] >= np.maximum(a, b))
    g = np.unique([r["log"] for r in data], return_inverse=True)[1].ravel()
    weights = np.random.default_rng(190624).multinomial(169, np.ones(169) / 169, 5000)
    for r in totals:
        if r["bank"] == "union" and r["layer"] == "mixed":
            r["or_count"] = np.maximum(a, b).sum()
            for other in ["coarse", "light", "full"]:
                diff = orig["union"] - orig[other]
                r[other + "_delta"] = diff.mean()
                r[other + "_ci"] = np.quantile(
                    (weights @ np.bincount(g, diff)) / (weights @ np.bincount(g)),
                    [0.025, 0.975],
                )
    csvwrite(out / "lane_union.csv", totals)
    csvwrite(out / "compression.csv", results)
