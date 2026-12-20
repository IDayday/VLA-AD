"""Fit independent response models only on actions queried by their own sampler."""

import argparse
import copy
import time
from pathlib import Path
import numpy as np
import torch
from fit_value import Readout
from gather_dm import ARMS, SEEDS, read, record, save, sha


def train_one(seed, x, y, count, keep, valid, dst, info):
    t = time.monotonic()
    torch.manual_seed(seed)
    model = Readout()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50, eta_min=1e-5)
    # Regressing the cell mean with its count differs from per-draw squared
    # loss only by a parameter-independent within-cell sum of squares.
    scale = count[keep].sum() / len(keep)
    weights = count[:, :, None]

    def error(j, denom):
        return ((model(x[j]) - y[j]).square() * weights[j]).sum((0, 1)) / denom

    best = None
    history = []
    for e in range(1, 51):
        model.train()
        total = 0.0
        for j in keep[torch.randperm(len(keep))].split(128):
            terms = error(j, scale * len(j))
            loss = terms[0] + 0.25 * (terms[1] + terms[2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            mse = error(valid, count[valid].sum()).tolist()
        assert np.isfinite(mse).all() and np.isfinite(total)
        history.append([e, total / len(keep), *mse])
        if best is None or mse[0] < best["mse"]:
            best = dict(
                epoch=e,
                mse=mse[0],
                state=copy.deepcopy(model.state_dict()),
                seed=seed,
                info=info,
            )
    f = dst.with_suffix(".tmp")
    torch.save(best, f)
    f.replace(dst)
    return dict(
        weights=sha(dst),
        epoch=best["epoch"],
        mse=best["mse"],
        fit_slots=int(count[keep].sum()),
        valid_slots=int(count[valid].sum()),
        history=history,
        seconds=time.monotonic() - t,
    )


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = read(out / "context.json")
    assert sha(out / "context.npz") == source["context"]
    with np.load(out / "context.npz") as f:
        x = torch.from_numpy(f["x"].astype("f"))
        validation = f["valid"]
        keep = torch.as_tensor(np.flatnonzero(~validation))
        valid = torch.as_tensor(np.flatnonzero(validation))
    mu = x[keep].mean(0)
    sd = x[keep].std(0, unbiased=False).clamp_min(1e-5)
    x = ((x - mu) / sd).clamp(-6, 6)
    assert x.shape == (2048, 1760) and (len(keep), len(valid)) == (1621, 427)
    stamp = sha(Path(__file__))
    save(out / "scale.npz", mu=mu.numpy(), sd=sd.numpy())
    for scope in ["full", "prob"]:
        u = x.clone()
        if scope == "prob":
            u[:, :-8] = 0.0
        for m in ["D0", "neg"]:
            for seed in SEEDS:
                src = out / f"{m}-{seed}.npz"
                recipe = read(src.with_suffix(".json"))
                assert recipe["combined"] == sha(src) and recipe["arms"] == list(ARMS)
                with np.load(src) as f:
                    y = torch.from_numpy(f["means"].astype("f"))
                    count = torch.from_numpy(f["count"].astype("f"))
                for i, arm in enumerate(ARMS):
                    stem = out / "weights" / f"{scope}-{m}-{seed}-{arm}"
                    stem.parent.mkdir(exist_ok=True, parents=True)
                    info = dict(
                        model=m,
                        seed=seed,
                        scope=scope,
                        arm=arm,
                        context=source["context"],
                        scale=sha(out / "scale.npz"),
                        training=recipe["combined"],
                        code=stamp,
                    )
                    dst = stem.with_suffix(".pt")
                    receipt = stem.with_suffix(".json")
                    if receipt.is_file():
                        prior = read(receipt)
                        assert prior["identity"] == info and prior["weights"] == sha(
                            dst
                        )
                        continue
                    result = train_one(seed, u, y[i], count[i], keep, valid, dst, info)
                    assert result["fit_slots"] + result["valid_slots"] == 409600
                    record(receipt, dict(identity=info, **result))
                    print(
                        stem.name,
                        result["epoch"],
                        round(result["mse"], 5),
                        round(result["seconds"], 2),
                        flush=True,
                    )
    apply(out, source, stamp)


def apply(out, source, stamp):
    with np.load(out / "context.npz") as f, np.load(out / "scale.npz") as a:
        test = torch.from_numpy(f["test"].astype("f"))
        ids = f["tests"]
        x = ((test - torch.from_numpy(a["mu"])) / torch.from_numpy(a["sd"])).clamp(
            -6, 6
        )
    assert x.shape == (876, 1760)
    sets = []
    for scope in ["full", "prob"]:
        u = x.clone()
        if scope == "prob":
            u[:, :-8] = 0.0
        for m in ["D0", "neg"]:
            preds = []
            for seed in SEEDS:
                group = []
                for arm in ARMS:
                    stem = out / "weights" / f"{scope}-{m}-{seed}-{arm}"
                    proof = read(stem.with_suffix(".json"))
                    dst = stem.with_suffix(".pt")
                    assert proof["weights"] == sha(dst)
                    pack = torch.load(dst, map_location="cpu", weights_only=True)
                    assert pack["info"] == proof["identity"]
                    identity = pack["info"]
                    assert (
                        identity["scale"] == sha(out / "scale.npz")
                        and identity["code"] == stamp
                        and identity["context"] == source["context"]
                    )
                    model = Readout()
                    model.load_state_dict(pack["state"], strict=True)
                    model.eval()
                    with torch.inference_mode():
                        y = model(u)
                        np.testing.assert_allclose(
                            model(u[:1]), y[:1], atol=2e-6, rtol=0
                        )
                    group.append(y.numpy())
                preds.append(np.stack(group))
            pred = np.stack(preds)
            assert pred.shape == (3, 4, len(ids), 8, 3) and np.isfinite(pred).all()
            z = pred[..., 0].argmax(-1)
            dest = out / f"action-{scope}-{m}.npz"
            save(dest, ids=ids, z=z, pred=pred)
            sets.append(dict(model=m, scope=scope, output=sha(dest), rows=len(ids)))
    record(out / "predicted.json", sets)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
