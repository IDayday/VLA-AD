"""Freeze the first opportunity in each remaining, previously untested log."""

from reserve19 import *


def fresh_ids():
    road = [r for r in map(json.loads, open(DIR / "actors.jsonl")) if r["sample"] == "road"]
    seen = {r["log"] for r in road[:640]}
    result = []
    for r in road[640:]:
        if r["log"] in seen or not r["lead"]:
            continue
        seen.add(r["log"])
        result.append(r["row"])
    assert len(result) == 41
    return result


if __name__ == "__main__":
    ids = fresh_ids()
    dest = DIR / "replication"
    dest.mkdir(exist_ok=True)
    todo = [i for i in ids if not (dest / (str(i) + ".json.gz")).exists()]
    print(len(todo), time.ctime(), flush=True)
    load19()
    with mp.get_context("fork").Pool(3, initializer=init) as pool:
        for j, item in enumerate(pool.imap_unordered(complete, todo)):
            write(item, dest)
            if j % 5 == 0:
                print(j, time.ctime(), flush=True)
