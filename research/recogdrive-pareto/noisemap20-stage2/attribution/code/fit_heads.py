"""Frozen FullFP with a separate equal-weight auxiliary model. Train-only selection."""

import argparse
import copy
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
import fit_value as base
from choice import calculate, threshold, TARGETS
from audit import summary


def sha_array(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def learn(seed, x, y, fit, valid, mu, sd, generator, dest):
    torch.manual_seed(seed)
    m = base.Readout()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, base.EPOCHS, eta_min=1e-5
    )
    history = []
    best = None
    idx = torch.as_tensor(fit)
    for epoch in range(1, base.EPOCHS + 1):
        m.train()
        total = 0.0
        for j in idx[torch.randperm(len(idx))].split(128):
            loss = (m(x[j]) - y[j]).square().mean((0, 1)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(j)
        scheduler.step()
        m.eval()
        with torch.inference_mode():
            mse = (m(x[valid]) - y[valid]).square().mean((0, 1)).tolist()
        assert np.isfinite(mse).all()
        history.append(
            dict(epoch=epoch, train=total / len(idx), held=mse, total=sum(mse))
        )
        if best is None or sum(mse) < best["mse"]:
            best = dict(
                epoch=epoch,
                mse=sum(mse),
                model=copy.deepcopy(m.state_dict()),
                mean=mu,
                sd=sd,
                generator=generator,
                seed=seed,
            )
    assert best["epoch"] == 1 + np.argmin([v["total"] for v in history])
    tmp = dest.with_suffix(".tmp")
    torch.save(best, tmp)
    tmp.replace(dest)
    return dict(
        seed=seed,
        epoch=best["epoch"],
        mse=best["mse"],
        weights=base.digest(dest),
        history=history,
    )


def calibration(pred, truth):
    out = []
    for j in range(8):
        by_class = {}
        for k, name in enumerate(TARGETS):
            a = pred[:, j, k]
            b = truth[:, j, k]
            groups = (a * 10).astype(int).clip(max=9)
            bins = []
            for v in range(10):
                ix = groups == v
                if ix.any():
                    bins.append(
                        [v, int(ix.sum()), float(a[ix].mean()), float(b[ix].mean())]
                    )
            by_class[name] = dict(
                pred=float(a.mean()),
                truth=float(b.mean()),
                mse=float(np.square(a - b).mean()),
                ece=sum(c * abs(p - y) for _, c, p, y in bins) / len(a),
                bins=bins,
            )
        out.append(by_class)
    return out


def report(z, score, g, raw, violated, pred, truth):
    # Average over the three matched training draws before log-grouped inference.
    actual = score.mean(1)
    x = np.arange(len(g))
    ref = z["D0"]
    all_scores = dict(
        S=actual[..., 0],
        F=actual[..., 7],
        FH=truth[..., 0],
        FP=truth[..., 1],
        FHP=truth[..., 2],
        FHS=(7 * truth[..., 0] + 5 * truth[..., 2]) / 12,
    )
    info = {}
    for name, q in z.items():
        changed = q != ref
        rows = {"switch": changed}
        for k, v in all_scores.items():
            a, b = v[x, ref], v[x, q]
            rows[k] = b
            rows[k + "_delta"] = b - a
            rows[k + "_better"] = changed & (b > a + 1e-6)
            rows[k + "_worse"] = changed & (b < a - 1e-6)
            rows[k + "_regret"] = v.max(-1) - b
        info[name] = dict(log_intervals=summary(rows, g), changes=int(changed.sum()))
    return dict(
        policies=info,
        order_violation=violated.mean((0, 1)).tolist(),
        order_violated_any=float(violated.any(-1).mean()),
        raw=calibration(raw, truth),
        clipped=calibration(pred, truth),
    )


def train(src, out, proof):
    torch.set_num_threads(3)
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "fit.json").exists()
    ids, x, _, held, z, keep, valid, group, h = base.inputs(src)
    old = json.loads((src / "fit.json").read_bytes())
    assert old["generator"] == h == json.loads(proof.read_bytes())["full"]["frozen"]
    assert old["labels"] == base.digest(src / "labels.npz") and old[
        "predictions"
    ] == base.digest(src / "predictions.npz")
    assert (
        sha_array(ids[keep]) == old["training_hash"]
        and sha_array(ids[valid]) == old["validation_hash"]
    )
    assert len(keep) == 6546 and len(valid) == 1646
    with np.load(src / "labels.npz") as y:
        order = np.argsort(y["row"])
        np.testing.assert_array_equal(y["row"][order], ids)
        s = y["score"][order, :24].reshape(-1, 3, 8, 9)
    hit = s[..., 8] == np.arange(8)
    f, p = s[..., 7], s[..., 3]
    np.testing.assert_array_equal(f, (s[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(f * s[..., 0], f * (7 + 5 * p) / 12, atol=1e-6)
    fh = f * hit
    y = torch.from_numpy(np.stack([fh, f * p, fh * p], axis=-1).mean(1).astype("f"))
    assert torch.all(y[:, :, 2] <= torch.minimum(y[:, :, 0], y[:, :, 1]) + 1e-6)
    mu = x[keep].mean(0)
    sd = x[keep].std(0, unbiased=False).clamp_min(1e-5)
    u = ((x - mu) / sd).clamp(-6, 6)
    v = ((z - mu) / sd).clamp(-6, 6)
    seeds = []
    pairs = []
    for j, seed in enumerate(base.SEEDS):
        dst = out / f"readout-{seed}.pt"
        rec = learn(seed, u, y, keep, valid, mu, sd, h, dst)
        seeds.append(rec)
        print(seed, rec["epoch"], rec["mse"], flush=True)
        values = []
        for folder, meta in [(src, old["seeds"][j]), (out, rec)]:
            path = folder / dst.name
            assert base.digest(path) == meta["weights"]
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck["generator"] == h and ck["seed"] == seed
            assert torch.equal(ck["mean"], mu) and torch.equal(ck["sd"], sd)
            m = base.Readout()
            m.load_state_dict(ck["model"], strict=True)
            m.eval()
            with torch.inference_mode():
                values.append(torch.cat([m(u[valid]), m(v)]).numpy())
        pairs.append(values)
    pairs = np.array(pairs)
    with np.load(src / "predictions.npz") as a:
        np.testing.assert_allclose(a["pred"], pairs[:, 0, len(valid) :], atol=2e-6)
        np.testing.assert_array_equal(a["row"], held)
    pi = x[valid, -8:].numpy()
    original, aux = pairs[:, :, : len(valid)].mean(0)
    q, margin, _, _ = calculate(original, aux, pi)
    match = threshold(q, margin)
    q, _, bad, clipped = calculate(original, aux, pi, match["cutoff"])
    assert int((q["D0"] != q["H4"]).sum()) == match["actual"]
    diagnostic = report(
        q, s[valid], group[ids[valid]], aux, bad, clipped, y[valid].numpy()
    )
    print("H4", match, flush=True)
    original, aux = pairs[:, :, len(valid) :].mean(0)
    q, margin, bad, _ = calculate(original, aux, z[:, -8:].numpy(), match["cutoff"])
    np.savez(
        out / "routes.npz", ids=held, margin=margin, raw=aux, original=original, **q
    )
    doc = dict(
        seeds=seeds,
        targets=TARGETS,
        weights=[1, 1, 1],
        generator=h,
        observations=x.shape[1],
        training_calls_reused=len(ids) * 24,
        extra_teacher_calls=0,
        split=old["split"],
        logs=old["logs"],
        training_hash=old["training_hash"],
        validation_hash=old["validation_hash"],
        labels=old["labels"],
        full_readouts=[k["weights"] for k in old["seeds"]],
        training_holdout=diagnostic,
        threshold=match,
        routes=base.digest(out / "routes.npz"),
        held_order_violation=bad.mean((0, 1)).tolist(),
        held_order_any=float(bad.any(-1).mean()),
    )
    tmp = out / "fit.tmp"
    tmp.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    tmp.replace(out / "fit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("src", "out", "proof"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    train(a.src, a.out, a.proof)
