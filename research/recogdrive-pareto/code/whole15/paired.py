"""Each scene contributes a single S0 draw. Neither inference path sees simulator outputs."""

from model import *
import train103 as t
from ds1_compare import keys, validate, load, columns
import json


@torch.no_grad()
def evaluate(m, head, dev, rank, slot, limit=None):
    m.eval()
    head.eval()
    refs = load(R / "meta/test_s0.json")[rank::16][:limit]
    step = t.TrajectorySampling(num_poses=40, interval_length=0.1)
    sim = t.PDMSimulator(step)
    scorer = t.PDMScorer(step)
    results = []
    with t.ThreadPoolExecutor(max_workers=2) as pool:
        pending = {i: pool.submit(t.load_test, row) for i, row in enumerate(refs[:3])}
        for i, row in enumerate(refs):
            h, hist, st, cache = pending.pop(i).result()
            if i + 3 < len(refs):
                pending[i + 3] = pool.submit(t.load_test, refs[i + 3])
            a = BatchFeature(
                data=dict(
                    his_traj=hist.reshape(1, 12).float().to(dev),
                    status_feature=st.reshape(1, 8).float().to(dev),
                )
            )
            torch.manual_seed(row["seed"])
            p, z = native(m, h.unsqueeze(0).to(dev), a)
            q, k = head.correct(p, a, z)
            rec = dict(
                token=row["token"], log=row["log"], seed=row["seed"], index=k.item()
            )
            for name, plan in [("base", p), ("full", q)]:
                arr = plan[0].cpu().numpy()
                assert arr.shape == (8, 3) and np.isfinite(arr).all()
                if name == "full" and not k.item():
                    assert torch.equal(p, q)
                    rec[name] = rec["base"]
                else:
                    metrics = t.asdict(
                        t.pdm_score(
                            copy.deepcopy(cache), t.Trajectory(arr), step, sim, scorer
                        )
                    )
                    rec[name] = [float(metrics[k]) for k in keys]
                rec[name + "_trajectory"] = arr.tolist()
            results.append(rec)
            if not rank and i % 100 == 0:
                print("navtest S0 paired", slot.name, i, len(refs), flush=True)
    for key in ("base", "full"):
        validate(np.asarray([r[key] for r in results]))
    c.retry(lambda: c.write(slot / f"scores-{rank:02d}.json", results))
    m.train()
    setup(m)
    head.train()
    return results


def aggregate(root, step):
    slot = root / f"step-{step:05d}"
    expected = load(R / "meta/test_s0.json")
    rows = [r for i in range(16) for r in load(slot / f"scores-{i:02d}.json")]
    ident = lambda rs: {r["token"]: (r["log"], r["seed"]) for r in rs}
    assert len(rows) == len(expected) == len(ident(rows)) == 12146 and ident(
        rows
    ) == ident(expected)
    raw, full = [validate(np.array([r[k] for r in rows])) for k in ("base", "full")]
    d = full - raw
    stats = lambda a: dict(zip(columns, a.mean(0).tolist()))
    rec = dict(
        status="COMPLETE",
        step=step,
        n=len(rows),
        tag=root.name,
        base=stats(raw),
        full=stats(full),
        delta=stats(d),
        wins=int((d[:, 0] > 1.0e-6).sum()),
        losses=int((d[:, 0] < -1.0e-6).sum()),
        changed=int(sum(r["index"] != 0 for r in rows)),
    )
    c.write(slot / "metrics.json", rec)
    history = [load(f) for f in sorted(root.glob("step-*/metrics.json"))]
    c.write(root / "history.json", history)
    c.write(root / "best.json", max(history, key=lambda x: x["full"]["PDMS"]))
    print("VERIFIED NAVTEST", json.dumps(rec), flush=True)
    return rec
