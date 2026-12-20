"""A small CPU readout. No gradients or state changes in the two trajectory generators."""
import argparse, copy, hashlib, os, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

SEEDS = (19, 37, 71)
EPOCHS = 50
ROOT = Path(os.environ["P1"])
DESIGN = ROOT / "design"
NUM = 8192


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def features(raw, p):
    return torch.from_numpy(np.column_stack((raw, p)).astype("f"))


def get(folder, tag):
    parts = []
    for rank in range(16):
        with np.load(folder / f"{tag}-{rank}.npz") as d:
            parts.append((d["row"], d["x"], d["pi"], d["sha"].item()))
    assert len(set(r[3] for r in parts)) == 1
    row, x, p = [np.concatenate([a[i] for a in parts]) for i in range(3)]
    assert len(np.unique(row)) == len(row)
    idx = np.argsort(row)
    return row[idx], features(x[idx], p[idx]), parts[0][-1]


def inputs(folder):
    ids, x, h = get(folder, "train")
    held, z, j = get(folder, "held")
    assert h == j and x.shape == (NUM, 1760) and z.shape == (512, 1760)
    with np.load(folder / "labels.npz") as v:
        assert v["sha"].item() == h
        q = np.argsort(v["row"])
        assert np.array_equal(v["row"][q], ids)
        a = v["score"][q, :24].reshape(NUM, 3, 8, 9)
    assert np.all((a[..., 7] == 0) | (a[..., 7] == 1))
    y = np.stack([a[..., 0] * a[..., 7], a[..., 7], a[..., 3]], axis=-1).mean(1)
    split = np.load(DESIGN / "split.npy")
    group = np.load(DESIGN / "group.npy")
    exact = np.random.default_rng(416019).choice(
        np.flatnonzero(split == 0), NUM, replace=False
    )
    assert np.array_equal(ids, np.sort(exact)) and np.all(split[held] == 1)
    assert not set(group[ids]) & set(group[held])
    logs = np.unique(group[ids])
    val = np.random.default_rng(416020).permutation(logs)[: round(len(logs) * 0.2)]
    keep = np.flatnonzero(~np.isin(group[ids], val))
    check = np.flatnonzero(np.isin(group[ids], val))
    assert not set(group[ids][keep]) & set(group[ids][check])
    assert len(check) > 100 and len(keep) > 5000
    return ids, x, torch.from_numpy(y.astype("f")), held, z, keep, check, group, h


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(nn.Linear(1536, 128), nn.SiLU(), nn.Dropout(0.1))
        self.head = nn.Sequential(
            nn.Linear(128 + 224, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 24)
        )

    def forward(self, x):
        return (
            self.head(torch.cat([self.vision(x[:, :1536]), x[:, 1536:]], dim=1))
            .view(-1, 8, 3)
            .sigmoid()
        )


def fit(s, x, y, keep, valid, dst, mu, sd, h):
    torch.manual_seed(s)
    model = Readout()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=1.0e-5)
    history = []
    best = None
    idx = torch.as_tensor(keep)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = 0.0
        for j in idx[torch.randperm(len(idx))].split(128):
            pred = model(x[j])
            xy = (pred - y[j]).square().mean((0, 1))
            loss = xy[0] + 0.25 * (xy[1] + xy[2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses += float(loss.detach()) * len(j)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            mse = (model(x[valid]) - y[valid]).square().mean((0, 1)).tolist()
        assert np.isfinite(mse).all()
        history.append(
            dict(
                epoch=epoch,
                train=losses / len(idx),
                R=mse[0],
                F=mse[1],
                progress=mse[2],
            )
        )
        if best is None or mse[0] < best["mse"]:
            best = dict(
                epoch=epoch,
                mse=mse[0],
                model=copy.deepcopy(model.state_dict()),
                mean=mu,
                sd=sd,
                generator=h,
                seed=s,
            )
    tmp = dst.with_suffix(".tmp")
    torch.save(best, tmp)
    tmp.replace(dst)
    return dict(
        seed=s,
        epoch=best["epoch"],
        mse=best["mse"],
        history=history,
        weights=digest(dst),
        parameters=sum(p.numel() for p in model.parameters()),
    )


def run(folder):
    torch.set_num_threads(3)
    start = time.monotonic()
    ids, x, y, held, z, keep, check, group, h = inputs(folder)
    mu = x[keep].mean(0)
    sd = x[keep].std(0, unbiased=False).clamp_min(1.0e-5)
    u = ((x - mu) / sd).clamp(-6, 6)
    v = ((z - mu) / sd).clamp(-6, 6)
    detail = []
    outputs = []
    for s in SEEDS:
        path = folder / f"readout-{s}.pt"
        data = fit(s, u, y, keep, check, path, mu, sd, h)
        detail.append(data)
        best = torch.load(path, map_location="cpu", weights_only=True)
        assert best["generator"] == h and data["epoch"] == best["epoch"]
        m = Readout()
        m.load_state_dict(best["model"], strict=True)
        m.eval()
        with torch.inference_mode():
            predictions = m(v)
            np.testing.assert_allclose(
                m(v[:1]).numpy(), predictions[:1].numpy(), atol=2.0e-6
            )
            outputs.append(predictions.numpy())
        print(
            "fit",
            s,
            data["epoch"],
            data["mse"],
            round(time.monotonic() - start, 1),
            flush=True,
        )
    raw = np.stack(outputs)
    predictions = raw.mean(0)
    q = predictions[:, :, 0].argmax(1)
    assert np.isfinite(raw).all()
    tmp = folder / "predictions.tmp"
    with tmp.open("wb") as f:
        np.savez(f, row=held, pred=raw, pi=z[:, -8:].numpy(), choice=q, sha=h)
    tmp.replace(folder / "predictions.npz")
    record = dict(
        seeds=detail,
        wall=time.monotonic() - start,
        generator=h,
        training_frames=len(ids),
        training_calls=len(ids) * 24,
        other_calls=len(ids),
        split=[len(keep), len(check), len(held)],
        logs=[len(np.unique(group[q])) for q in (ids[keep], ids[check], held)],
        outcome_mean=y[keep].mean((0, 1)).tolist(),
        observations=1760,
        training_hash=hashlib.sha256(ids[keep].tobytes()).hexdigest(),
        validation_hash=hashlib.sha256(ids[check].tobytes()).hexdigest(),
        predictions=digest(folder / "predictions.npz"),
        labels=digest(folder / "labels.npz"),
    )
    finished = folder / "fit.json"
    tmp = finished.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(finished)
    print(
        "complete",
        record["split"],
        record["logs"],
        round(record["wall"], 1),
        flush=True,
    )


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("folder", type=Path)
    run(opt.parse_args().folder)
