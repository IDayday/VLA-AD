"""Unfiltered inclusion. Unknown interaction is never a negative event label."""

import events as ev, inspect, multiprocessing as mp, lzma, time, sys
from split_ic import *
from data19 import ok
from run import replay

# The old function scanned four references. Use every library candidate as a reference.
s = inspect.getsource(ev.label)
assert s.count("dest[:4]") == 2
exec(s.replace("dest[:4]", "dest"), ev.__dict__)


def process(i):
    r = byindex[i]
    plans, n = inputs[i]
    if not sum(n):
        return dict(idx=i, n=n, valid=0)
    raw = lzma.decompress(ev.run.k.c.retry(lambda: ev.run.k.metric(r).read_bytes()))
    y, _, c = replay.sim(raw, plans, False)
    x = replay.tr.sim.latest[1:, :, :3].copy()
    assert x.shape == (sum(n), 41, 3)
    labels = ev.label(c, x)
    v = ok(y)
    # Corridor-local order is only comparable for the same selected crossing.
    z = dict(idx=i, n=n, valid=int(v.sum()), F=v, **labels)
    return z


if __name__ == "__main__":
    start = time.monotonic()
    ev.graphs = ev.maps()
    data = get(X / "samples.json")
    byindex = {r["idx"]: r for key in ["natural", "turn"] for r in data[key]}
    with np.load(X / "library.npz") as file:
        inputs = {i: (file[str(i)], file["n" + str(i)]) for i in byindex}
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        ids = list(byindex)
        for j, ix in enumerate([ids[:2], ids[2:32], *np.array_split(ids[32:], 12)]):
            path = X / f"events/{j:02d}.json"
            if not path.exists():
                dump(path, pool.map(process, [int(i) for i in ix]))
            assert [r["idx"] for r in get(path)] == list(ix)
            print(j, len(ix), time.monotonic() - start, flush=True)
