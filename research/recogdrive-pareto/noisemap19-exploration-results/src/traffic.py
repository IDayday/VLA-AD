"""Secondary analysis of previously checked V2.2 labels. No independent permission available."""
from protocol import *
import gzip


def summarize(z, items):
    for l in items:
        assert z["actor"] == l["lead"] and l["gap"] >= 0.1 and l["error"] <= 1e-6
        assert all(l["raw"][j] == 1 for j in (0, 1, 2, 3, 5))
        assert (l["grade"] == "strict") == (l["action"] == "follow")
    f = [l for l in items if l["action"] == "follow"]
    c = [l for l in items if l["action"] != "follow" and l["counterfactual"]]
    p = [l for l in c if l["evidence"] == "cruise_and_matched"]
    v = dict(
        strict_follow=bool(f),
        conditional=bool(c),
        pair=bool(f and c),
        paced=bool(f and p),
    )
    for tag, b in [("all", c), ("paced", p)]:
        if b and f:
            win = lambda q: max(q, key=lambda l: l["s4"])
            d = win(b)["s4"] - win(f)["s4"]
            v[tag + "_extra_m"] = d
            v[tag + "_over_2m"] = d > 2
            v[tag + "_gap_m"] = win(b)["gap"]
    return v


rows = []
for name, n in [("checkpaced", 161), ("replication", 39)]:
    a = [
        json.loads(gzip.decompress(p.read_bytes()))
        for p in sorted(
            (Path(os.environ["BANK_ROOT"]) / "interact19" / name).glob("*.json.gz")
        )
    ]
    q = [z for z in a if z["active"]]
    assert len(q) == n
    for subset, sel in [("all", q), ("moving", [z for z in q if z["moving"]])]:
        for method in ("old", "all", "old16", "mix16"):
            values = []
            for z in sel:

                def pool(source):
                    return [l for l in z["labels"] if l["source"] == source]

                old = pool("legacy")
                mix = old[:8] + pool("time")[:4] + pool("cruise")[:4]
                items = {
                    "old": old,
                    "all": z["labels"],
                    "old16": old[:16],
                    "mix16": mix,
                }[method]
                v = summarize(z, items)
                if method in ("old", "all"):
                    assert (
                        v["pair"] == z[method]["choice"]
                        and v["paced"] == z[method]["paced"]
                    )
                values.append(v)
            row = dict(
                sample=name,
                layer=subset,
                method=method,
                frames=len(sel),
                logs=len(set(z["log"] for z in sel)),
                source_attempts=np.sum([z["budget"] for z in sel], axis=0),
            )
            for k in sorted(set().union(*(v.keys() for v in values))):
                vs = [v[k] for v in values if k in v]
                row[k] = (
                    np.mean(vs)
                    if k.endswith("_m") and not k.endswith("2m")
                    else sum(vs)
                )
            rows.append(row)
csvwrite(out / "conditional.csv", rows)
