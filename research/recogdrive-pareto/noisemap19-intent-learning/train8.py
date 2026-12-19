"""Single-process server entry. Census needs only NumPy and the prior archives."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np

import cache8
from maneuvers import ARMS, NAMES, prepare, fit_gaussians, encoding, router_targets, select
from evaluate8 import evaluate, summarize


def chunks(items, batch):
    for pos in range(0, len(items), batch):
        yield items[pos:pos + batch]


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def features(items, getctx, batch):
    out = []
    for group in chunks(items, batch):
        ctx = getctx([r["row"] for r in group])
        a = ctx["action_input"]
        blocks = (ctx["vl_features"].mean(1), a.his_traj, a.status_feature)
        out.append(np.column_stack([x.detach().cpu().numpy().reshape(len(group), -1) for x in blocks]))
    return np.concatenate(out)


def route(x, y, x_eval, device, dest, seed):
    """Small train-only soft-label classifier. Frozen once, shared by all trained arms."""
    import torch
    torch.manual_seed(seed)
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    mu, sd = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-4)
    normalize = lambda a: ((a - mu) / sd).clamp(-5, 5)
    x = normalize(x)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    head = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.SiLU(),
                               torch.nn.Linear(64, 8)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    for _ in range(60):
        val = -(y * head(x).log_softmax(1)).sum(1).mean()
        if not torch.isfinite(val):
            raise FloatingPointError("Non-finite router loss")
        opt.zero_grad(set_to_none=True)
        val.backward()
        opt.step()
    torch.save(dict(head=head.state_dict(), mean=mu, std=sd), dest / "route.pt")
    with torch.no_grad():
        z = normalize(torch.as_tensor(x_eval, device=device, dtype=torch.float32))
        return head(z).softmax(1).cpu().numpy()


def train_arm(model, getctx, arm, data, prior, opt, path):
    import torch
    from dit import Adapter, loss
    if arm == "c2":
        return None, 0
    torch.manual_seed(opt.seed)
    adapter = Adapter(model)
    optim = torch.optim.AdamW(adapter.parameters(), lr=opt.lr)
    schedule, choice, noise, drop, phase = [np.random.default_rng(opt.seed + j) for j in range(5)]
    orders = [phase.permutation(sorted(r["bins"])) for r in data]
    updates = 0
    for epoch in range(opt.epochs):
        values, labels = [], []
        for ix in chunks(schedule.permutation(len(data)), opt.batch):
            rows = [data[i]["row"] for i in ix]
            picks = [select(data[i], arm, epoch, choice, orders[i]) for i in ix]
            plans, classes = zip(*picks)
            ids = np.asarray(classes)
            labels.extend(ids.tolist())
            # Null replaces both the source and the explicit label.
            ids = np.where(drop.random(len(ix)) < opt.dropout, -1, ids)
            code = encoding(ids, arm, prior)
            optim.zero_grad(set_to_none=True)
            value = loss(model, adapter, getctx(rows), np.stack(plans), code,
                         int(noise.integers(2**31)))
            if not torch.isfinite(value):
                raise FloatingPointError("Non-finite denoising loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            updates += 1
            values.append(float(value.detach()))
        stats = dict(epoch=epoch+1, loss=float(np.mean(values)), updates=updates,
                     exposure_null_then_8=np.bincount(np.asarray(labels)+1, minlength=9).tolist())
        with (path / "learning.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if epoch + 1 in (1, 4, 8, opt.epochs):
            torch.save(adapter.state_dict(), path / f"adapter-{epoch+1}.pt")
            print(arm, stats, flush=True)
    return adapter.eval(), updates


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--mode", choices=("census", "smoke", "pilot", "repeat"), default="pilot")
    cli.add_argument("--arms", default="c2,multi,intent,prior,joint,balanced")
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--lr", type=float, default=.001)
    cli.add_argument("--beta", type=float, default=.65)
    cli.add_argument("--dropout", type=float, default=.1)
    cli.add_argument("--seed", type=int, default=19)
    cli.add_argument("--eval-key", type=int, default=43)
    cli.add_argument("--budgets", action="store_true", help="also run top3 and top1 with 16 slots")
    opt = cli.parse_args()
    arms = opt.arms.split(",")
    if set(arms) - set(ARMS) or len(set(arms)) != len(arms):
        cli.error("choose distinct arms from " + ",".join(ARMS))
    if (not 0 <= opt.dropout < 1 or not 0 <= opt.beta <= 1 or min(opt.batch, opt.epochs, opt.lr) <= 0
            or min(opt.seed, opt.eval_key) < 0):
        cli.error("invalid parameters")
    tiny = opt.mode == "smoke"
    if tiny:
        opt.epochs = 2
    train = cache8.load("train")
    test = cache8.load("eval" if opt.mode == "repeat" else "cal")
    if tiny:
        train, test = train[:16], test[:4]
    if not train or not test or {r["log"] for r in train} & {r["log"] for r in test}:
        raise ValueError("Empty or overlapping split")
    info = dict(index=cache8.counts, names=NAMES, train=prepare(train), evaluation=prepare(test))
    prior = fit_gaussians(train, opt.beta)
    info["identity_fallback"] = prior["fallback"].tolist()
    print(json.dumps(info), flush=True)
    if opt.mode == "census":
        return
    dest = Path(os.environ["RUN_ROOT"])
    if not dest.is_absolute() or dest.exists():
        raise ValueError("Use a new absolute private RUN_ROOT")
    dest.mkdir(parents=True)
    save(dest / "options.json", vars(opt))
    save(dest / "counts.json", info)
    np.savez(dest / "prior.npz", **prior)

    import torch
    from bridge import create
    from dit import sample, smoke
    torch.manual_seed(opt.seed)
    model, getctx = create()
    candidate = next(r for r in train if len(r["ids"]))
    j = candidate["ids"][0]
    lab = int(candidate["labels"][j])
    ctx = getctx([candidate["row"]])
    check = smoke(model, ctx, candidate["p"][[j]], encoding([-1], "multi", prior),
                  encoding([lab], "joint", prior))
    # Verify a cached F-passing training witness with the same evaluation path.
    v = cache8.replay8([candidate["row"]], candidate["p"][[j]])
    np.testing.assert_allclose(v["track"][0], candidate["track"][j], atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(v["PDMS"][0], candidate["score"][j, 0], atol=1e-5, rtol=1e-5)
    if not v["F"][0]:
        raise ValueError("Archive replay F mismatch")
    save(dest / "checks.json", check)
    print("C2 checks", check, flush=True)
    prob = route(features(train, getctx, opt.batch), router_targets(train),
                 features(test, getctx, opt.batch), model.ddim_t.device, dest, opt.seed)
    np.savez(dest / "eval.npz", prob=prob, natural=[r["natural"] for r in test],
             group=np.unique([r["log"] for r in test], return_inverse=True)[1].ravel())
    for arm in arms:
        start = time.monotonic()
        path = dest / arm
        path.mkdir()
        adapter, updates = train_arm(model, getctx, arm, train, prior, opt, path)
        training_seconds = time.monotonic() - start

        def generate(row, code, keys):
            parts = []
            for ix in chunks(np.arange(len(keys)), opt.batch):
                ctx = getctx([row] * len(ix))
                result = sample(model, adapter, ctx, tuple(v[ix] for v in code), keys[ix].tolist())
                parts.append(result.detach().cpu().numpy())
            return np.concatenate(parts)

        metrics, trace = evaluate(test, prob, arm, prior, generate, cache8.replay8,
                                  opt.budgets, opt.eval_key)
        np.savez(path / "per_frame.npz", **metrics)
        np.save(path / "trace.npy", trace)
        report = summarize(test, metrics, trace)
        save(path / "summary.json", dict(metrics=report, updates=updates, train_s=training_seconds,
                                         total_s=time.monotonic()-start))
        main = report.get("natural", report["all"])
        print(arm, {k: main[k]["mean"] for k in ("hit", "pair", "single_PDMS", "single_F",
                                                "uniform_classes")}, flush=True)


if __name__ == "__main__":
    main()
