import gzip, json, sys, glob
from collections import Counter


def analyze(name):
    a = [json.load(gzip.open(q)) for q in glob.glob(name + "/*.json.gz")]
    b = [r for r in a if r["active"]]
    print(name, len(a), len(b), len(set(r["log"] for r in b)), sum(q["moving"] for q in b))
    for k in ["old", "new", "union"]:
        print(k, dict(sum((Counter(r[k]) for r in b), Counter())))
    print(
        "total",
        sum(r["nprev"] for r in b),
        sum(r["candidates"] for r in b),
        sum(r["verified"] for r in b),
        sum((Counter(r["actions"]) for r in b), Counter()),
    )
    print("why", sum((Counter(r["why"]) for r in b), Counter()))
    print(
        "old+,new-,old-,new+",
        Counter((r["old"]["both"], r["new"]["both"], r["union"]["both"]) for r in b),
    )


if __name__ == "__main__":
    a = list(map(json.loads, open("actors.jsonl")))
    for s in ("road", "mixed", "trial"):
        for f in ("dev", "hold"):
            b = [
                r
                for r in (a[:640] if s == "trial" else a)
                if r["split"] == f and (s == "trial" or r["sample"] == s)
            ]
            print(
                s,
                f,
                len(b),
                [sum(bool(r[k]) for r in b) for k in ["lead", "adj", "cross"]],
                sum(r["lead"] and r["adj"] > 0 for r in b),
            )
    for n in sys.argv[1:]:
        analyze(n)
