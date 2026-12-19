"""Train nested controls with the original frozen C2. See SERVER_CODEX.md."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noisemap19-intent-learning"))
import cache8
from maneuvers import prepare, classify, select, router_targets, encoding
from train8 import chunks, features, route, save
from evaluate8 import evaluate, summarize
from probe_v1 import metrics, log_mean
import bank_v2

ARMS = ("c2", "intent", "center", "scene", "retain", "equal", "quality")


def condition(y):
    return encoding(y, "intent", None)


def draw_target(r, arm, rng):
    if arm not in ("equal", "quality"):
        return select(r, "intent", 0, rng, None)
    if not len(r["ids"]):
        return r["gt"], -1
    # The same frame provides all candidate classes. Never borrow a neighbor's label.
    k = int(rng.choice(sorted(r["bins"])))
    ids = r["bins"][k]
    score = r["score"][ids, 0].astype(float)
    w = np.exp((score - score.max()) / .05)
    p = (.5 / len(ids) + .5 * w / w.sum() if arm == "quality"
         else np.full(len(ids), 1. / len(ids)))
    return r["p"][rng.choice(ids, p=p)], k


def keep_targets(train, model, getctx, batch):
    """One pre-defined frozen single rollout per training frame; never from eval."""
    import dit
    ps, eligible, ys = [], [], []
    for ix in chunks(np.arange(len(train)), batch):
        rows = [train[i]["row"] for i in ix]
        p = dit.sample(model, None, getctx(rows), condition([-1]*len(ix)),
                       [7300000 + int(i) for i in ix]).cpu().numpy()
        score = cache8.replay8(rows, p)
        ps.append(p)
        ys.append(classify(score["track"]))
        eligible.append(score["F"] & (score["PDMS"] >= .90))
    return tuple(np.concatenate(v) for v in (ps, ys, eligible))


def bind(module, ctx):
    return module.bind(ctx) if hasattr(module, "bind") else module


def fit(model, getctx, data, teacher, arm, opt, path):
    if arm == "c2":
        return None, 0
    import torch
    import dit
    from adapters_v2 import Conditional, retention
    torch.manual_seed(opt.seed)
    m = dit.Adapter(model) if arm == "intent" else Conditional(model, scene=arm != "center")
    optim = torch.optim.AdamW(m.parameters(), lr=opt.lr)
    schedule, choice, noise, drop, reg = [np.random.default_rng(opt.seed+j) for j in range(5)]
    updates = 0
    for epoch in range(1, opt.epochs+1):
        records = []
        counts = np.zeros(9, dtype=int)
        for ix in chunks(schedule.permutation(len(data)), opt.batch):
            rows = [data[j]["row"] for j in ix]
            plans, y = zip(*(draw_target(data[j], arm, choice) for j in ix))
            ids = np.where(drop.random(len(ix)) < .1, -1, y)
            counts += np.bincount(np.asarray(y) + 1, minlength=9)
            ctx = getctx(rows)
            optim.zero_grad(set_to_none=True)
            apply = bind(m, ctx)
            main = dit.loss(model, apply, ctx, np.stack(plans), condition(ids),
                            int(noise.integers(2**31)))
            keep = main.new_zeros(())
            if arm in ("retain", "equal", "quality"):
                keep = retention(model, apply, ctx, *(a[ix] for a in teacher),
                                 int(reg.integers(2**31)))
            value = main + opt.lam * keep
            if not torch.isfinite(value):
                raise ValueError("Non-finite objective")
            value.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            records.append([main.detach().item(), keep.detach().item(), (ids < 0).mean()])
            updates += 1
        a, b, c = np.mean(records, 0)
        rec = dict(epoch=epoch, mse=a, preservation=b, null_fraction=c, exposure_null_then_8=counts.tolist(), updates=updates)
        with (path / "train.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)
        if epoch in (1, 4, opt.epochs):
            print(arm, rec, flush=True)
            torch.save(m.state_dict(), path / f"adapter-{epoch}.pt")
    return m.eval(), updates


def joint_metrics(traces, test, frozen):
    # v1 evaluate8 trace: requested class, executed class, plan class, F, PDMS, NC.
    data = np.stack(traces, 1)
    seen = np.stack([r["support"] for r in test])
    grid = data[:, :, 1:9, 1:]
    result, stable_n = metrics(grid, seen)
    for tag, available in (("long", [0, 1, 2, 3]), ("lateral_proxy", [4, 5, 6, 7])):
        support = seen & np.isin(np.arange(8), available)
        q, _ = metrics(grid, support)
        for k in ("pair", "hit", "stable_pair", "stable_hit"):
            result[tag + "_" + k] = q[k]
    single = data[:, :, 0]
    base = np.stack(frozen, 1)[:, :, 0]
    ok = (single[:, :, 3] == 1) & (single[:, :, 4] >= .90)
    old = (base[:, :, 3] == 1) & (base[:, :, 4] >= .90)
    result.update(kept=(ok & old).mean(1), lost=(old & ~ok).mean(1),
                  gained=(ok & ~old).mean(1), zero=(single[:, :, 4] == 0).mean(1),
                  single_F=single[:, :, 3].mean(1), single_PDMS=single[:, :, 4].mean(1),
                  single_NC=single[:, :, 5].mean(1),
                  stable_two=np.where(seen.sum(1) >= 2, (stable_n >= 2).astype(float), np.nan))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "pilot", "repeat"), default="pilot")
    parser.add_argument("--data", choices=("legacy", "bank"), default="legacy")
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--lam", type=float, default=1.)
    opt = parser.parse_args()
    arms = opt.arms.split(",")
    if (not set(arms) <= set(ARMS) or len(set(arms)) != len(arms) or arms[0] != "c2"
            or min(opt.limit, opt.epochs, opt.batch, opt.lr, opt.lam) <= 0):
        parser.error("Start with c2 and pass valid distinct arms and positive settings")
    tiny = opt.mode == "smoke"
    if tiny:
        opt.epochs = 2
    dest = Path(os.environ["RUN_ROOT"])
    if not dest.is_absolute() or dest.exists():
        raise ValueError("Provide a fresh absolute RUN_ROOT outside the repository")
    dest.mkdir(parents=True)
    save(dest / "options.json", vars(opt))
    if opt.data == "legacy":
        train = cache8.load("train")
        prepare(train)
    else:
        train = bank_v2.load_train(16 if tiny else opt.limit, seed=1957)
    test = cache8.load("eval" if opt.mode == "repeat" else "cal")
    if tiny:
        train, test = train[:16], test[:4]
    prepare(test)
    if not train or not test or {r["log"] for r in train} & {r["log"] for r in test}:
        raise ValueError("Empty or overlapping source split")
    import torch
    import bridge
    import dit
    torch.manual_seed(opt.seed)
    model, getctx = bridge.create()
    a = next(r for r in train if len(r["ids"]))
    i = a["ids"][0]
    checks = dit.smoke(model, getctx([a["row"]]), a["p"][[i]], condition([-1]),
                       condition([a["labels"][i]]))
    prob = route(features(train, getctx, opt.batch), router_targets(train),
                 features(test, getctx, opt.batch), model.ddim_t.device, dest, opt.seed)
    logs = np.unique([r["log"] for r in test], return_inverse=True)[1].ravel()
    nat = np.asarray([r["natural"] for r in test])
    np.savez(dest / "eval.npz", natural=nat, group=logs, prob=prob,
             support=np.stack([r["support"] for r in test]),
             scene=np.array([r["row"]["token"] for r in test]))
    teacher = None
    if set(arms) & {"retain", "equal", "quality"}:
        start = time.monotonic()
        teacher = keep_targets(train, model, getctx, opt.batch)
        checks.update(teacher_s=time.monotonic()-start, teacher_pass=int(teacher[2].sum()))
    checks.update(train=len(train), evaluation=len(test), train_empty=sum(not r["bins"] for r in train))
    save(dest / "checks.json", checks)
    frozen = None
    for arm in arms:
        path = dest / arm
        path.mkdir()
        start = time.monotonic()
        m, updates = fit(model, getctx, train, teacher, arm, opt, path)
        train_s = time.monotonic()-start
        if arm not in ("c2", "intent"):
            ctx = getctx([r["row"] for r in test[:opt.batch]])
            n = len(ctx["vl_features"])
            with torch.no_grad():
                null = condition([-1]*n)
                p = dit.sample(model, bind(m, ctx), ctx, null, 97)
                ref = dit.sample(model, None, ctx, null, 97)
                torch.testing.assert_close(p, ref, atol=1e-5, rtol=1e-6)

        @torch.no_grad()
        def generate(row, code, keys):
            parts = []
            for ix in chunks(np.arange(len(keys)), opt.batch):
                ctx = getctx([row]*len(ix))
                p = dit.sample(model, bind(m, ctx), ctx, tuple(v[ix] for v in code), keys[ix].tolist())
                parts.append(p.cpu().numpy())
            return np.concatenate(parts)

        traces = []
        keys = (91, 137) if opt.mode == "repeat" else (43, 73)
        for key in keys:
            vals, trace = evaluate(test, prob, "intent", None, generate, cache8.replay8,
                                   compare_budget=False, key=key)
            save(path / f"key{key}.json", summarize(test, vals, trace))
            traces.append(trace)
        if arm == "c2":
            frozen = traces
        perf = joint_metrics(traces, test, frozen)
        np.savez(path / "frames.npz", **perf)
        np.save(path / "trace.npy", np.stack(traces, 1))
        result = {k: log_mean(v[nat], logs[nat]) for k, v in perf.items()}
        save(path / "summary.json", dict(natural=result, updates=updates, train_s=train_s,
                                         total_s=time.monotonic()-start))
        print(arm, {k: result[k]["mean"] for k in
                    ("pair", "stable_pair", "lost", "gained", "single_F", "single_PDMS")}, flush=True)


if __name__ == "__main__":
    main()
