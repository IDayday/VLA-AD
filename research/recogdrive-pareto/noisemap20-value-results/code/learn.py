"""Fit the predeclared switch estimators. Never read external evaluation scores here."""
from pathlib import Path
import os, sys, json, time, copy
import numpy as np
import torch
from torch import nn
import fit_value as original
import switch_value as sw

ROOT = Path(os.environ["NEW"])


class Network(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.d = {"V1": 4, "V2": 4, "V3": 9, "shift": 9}[mode]
        self.vision = nn.Sequential(nn.Linear(1536, 128), nn.SiLU(), nn.Dropout(0.1))
        self.final = nn.Sequential(
            nn.Linear(360, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, self.d * 8)
        )

    def forward(self, x):
        a = self.final(torch.cat((self.vision(x[:, :1536]), x[:, 1536:]), 1)).view(
            -1, 8, self.d
        )
        if self.mode == "V1":
            return a.sigmoid()
        if self.mode == "V2":
            return a
        return torch.cat(
            [a[:, :, :5], a[:, :, 5:8].sigmoid(), nn.functional.softplus(a[:, :, 8:])],
            2,
        )


def supervision(frame, r, mode):
    s = frame[..., 0]
    f = frame[..., 7]
    w = f * (frame[..., 8] == np.arange(8))
    if mode == "V1":
        return np.stack([s, f, w, w * s], -1).mean(1)
    if mode == "shift":
        # Rotating the other seven requests preserves every marginal.
        u = np.roll(frame, 1, axis=1)
        u[np.arange(len(r)), :, r] = frame[np.arange(len(r)), :, r]
        a = sw.targets(u, r)
        np.testing.assert_allclose(
            a[..., :5], sw.targets(frame, r)[..., :5], atol=1e-12
        )
        return a
    return sw.targets(frame, r)[..., : 4 if mode == "V2" else 9]


def pad(x):
    r = x[:, -8:].argmax(1)
    return torch.cat((x, nn.functional.one_hot(r, 8).float()), 1), r.numpy()


def fit(seed, mode, fold="main"):
    torch.set_num_threads(1)
    src = ROOT / "full"
    ids, x, _, held, v, train, valid, group, h = original.inputs(src)
    assert (len(train), len(valid)) == (6546, 1646)
    x, r = pad(x)
    v, rv = pad(v)
    if fold != "main":
        # Independent inner holdout for each out-of-fold model, disjoint from external tuning logs.
        logs = np.random.default_rng(217).permutation(np.unique(group[ids[train]]))
        chunk = np.array_split(logs, 3)[int(fold)]
        left = logs[~np.isin(logs, chunk)]
        valid = train[np.isin(group[ids[train]], left[: len(left) // 5])]
        held = train[np.isin(group[ids[train]], chunk)]
        train = train[np.isin(group[ids[train]], left[len(left) // 5 :])]
        v, rv = x[held], r[held]
        held = ids[held]
    assert not set(group[ids[train]]) & set(group[held])
    a = np.load(src / "labels.npz")
    q = a["score"][a["row"].argsort(), :24].reshape(-1, 3, 8, 9)
    t = supervision(q, r, mode)
    if mode == "V3":
        with np.load(ROOT / "targets.private.npz") as d:
            np.testing.assert_array_equal(t, d["targets"][d["row"].argsort()])
    y = torch.tensor(t, dtype=torch.float32)
    mask = torch.tensor(r[:, None] != np.arange(8), dtype=torch.float32)[:, :, None]
    mu = x[train].mean(0)
    sd = x[train].std(0, unbiased=False).clamp_min(1.0e-5)
    u = ((x - mu) / sd).clamp(-6, 6)
    v = ((v - mu) / sd).clamp(-6, 6)
    torch.manual_seed(seed)
    m = Network(mode)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50, eta_min=1.0e-5)

    def loss(ix):
        return ((m(u[ix]) - y[ix]).square() * mask[ix]).sum() / (len(ix) * 7)

    best = np.inf
    history = []
    for e in range(1, 51):
        m.train()
        for ix in torch.as_tensor(train)[torch.randperm(len(train))].split(128):
            opt.zero_grad(set_to_none=True)
            loss(ix).backward()
            opt.step()
        schedule.step()
        m.eval()
        with torch.inference_mode():
            l = loss(valid).item()
            history.append(l)
            if l < best:
                best = l
                epoch = e
                weights = copy.deepcopy(m.state_dict())
    assert np.isfinite(history).all()
    m.load_state_dict(weights)
    with torch.inference_mode():
        pred = m(torch.cat([u[valid], v])).numpy()
    if mode == "V1":
        pred = pred - pred[np.arange(len(pred)), np.r_[r[valid], rv]][:, None]
    pred[np.arange(len(pred)), np.r_[r[valid], rv]] = 0
    assert np.isfinite(pred).all()
    if pred.shape[-1] == 9:
        assert pred[..., 5:].min() >= 0
    prefix = ROOT / "switch" / f"{mode}-{seed}-{fold}"
    prefix.parent.mkdir(exist_ok=True)
    torch.save(
        dict(mu=mu, sd=sd, model=weights, epoch=epoch, sha=h), prefix.with_suffix(".pt")
    )
    np.savez(
        prefix.with_suffix(".npz"),
        pred=pred,
        valid=ids[valid],
        held=held,
        sha=h,
        curve=history,
        epoch=epoch,
    )
    print(mode, seed, fold, epoch, best, flush=True)


if __name__ == "__main__":
    fit(int(sys.argv[2]), sys.argv[1], *sys.argv[3:])
