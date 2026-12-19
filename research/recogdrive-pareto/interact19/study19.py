from verify_actor import *
from collections import Counter


def one(i, compare=True):
    x = scene(i)
    r = corridor(x)
    record = dict(row=i, token=x.r["token"], log=x.r["log"], active=False)
    if not r or not r.adj:
        return record
    tr = tracks(x)
    live = neighbors(x, r, tr)
    targets = need(x, r, live)
    if not targets:
        return record
    lead = targets[0]
    x.official(original(x))
    obstacles(x)
    ctx = reasons(x)
    prior, nold = carried(i, x, r, ctx, live, lead) if compare else ([], 0)
    generator = build
    if os.getenv("STAGE") == "first":
        from initial19 import build as generator
    p, m = generator(x, r, live, lead)
    why = Counter()
    tried = audit(x, r, ctx, p, why) if len(p) else []
    hit = attest(x, r, live, lead, tried, m)
    oldm = facts(prior, live)
    newm = facts(hit, live)
    union = facts(prior + hit, live)
    labels = witness(x, r, lead, live, hit)
    record.update(
        cruise=cruise_conflict(x, r, lead),
        refs=[
            dict(
                index=d["prior_index"],
                action=d["action"],
                mode=d["mode"],
                order=d["order"],
                counterfactual=d["conflict"],
            )
            for d in prior
        ],
    )
    record.update(
        active=True,
        actor=lead,
        moving=bool(live[lead].move > 4),
        nprev=nold,
        candidates=len(p),
        verified=len(tried),
        why=why,
        old=oldm,
        new=newm,
        union=union,
        labels=labels,
        actions=Counter(h["action"] for h in hit),
        front_s=live[lead].s[0],
        end_s=live[lead].s[-1],
        speed=float(x.speed),
    )
    return record


def write(r, folder):
    p = folder / (str(r["row"]) + ".json.gz")
    data = json.dumps(r, allow_nan=False, default=lambda a: a.item(), separators=(",", ":")).encode()
    atomic_write(p, gzip.compress(data, compresslevel=1))
    assert gzip.decompress(report.read(p)) == data


def selected(split):
    a = [json.loads(q) for q in open(DIR / "actors.jsonl")]
    ix = [r for r in a if r["sample"] == "road"][:640]
    assert len(ix) == 640
    return [r["row"] for r in ix if r["split"] == split and r["lead"]]


def run():
    group, split = sys.argv[1:3]
    ids = selected(split)
    dest = DIR / group
    dest.mkdir(exist_ok=True)
    n = int(sys.argv[3])
    jobs = [i for i in ids if not (dest / (str(i) + ".json.gz")).exists()]
    print("batch", len(jobs), time.ctime(), flush=True)
    load19()
    with mp.get_context("fork").Pool(n, initializer=init) as pool:
        for j, a in enumerate(pool.imap_unordered(one, jobs)):
            write(a, dest)
            if j % 10 == 0:
                print(j, time.ctime(), flush=True)


if __name__ == "__main__":
    run()
