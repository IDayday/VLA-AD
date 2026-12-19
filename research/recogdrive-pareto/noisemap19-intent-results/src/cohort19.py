from common19 import *

meta = get(W / "roadmeta.json")
g = np.random.default_rng(45519)
q = {}
for k, n in zip(("pilot", "fit", "cal", "eval"), (32, 112, 32, 80)):
    rr = [
        r
        for r in samples["natural"]
        if fold.get(group(r)) == k and meta[str(r["idx"])]["eligible"]
    ]
    assert len(rr) >= n
    q[k] = [rr[i] for i in g.permutation(len(rr))[:n]]
s = get(W / "split.json")
s["progress"] = {
    k: dict(n=len(rr), logs=len(set(map(group, rr))), sha256=digest(rr))
    for k, rr in q.items()
}
q["all"] = sum(q.values(), [])
put(W / "cohort_digest.json", s)
put(W / "acohort.json", q)
print(s["progress"])
