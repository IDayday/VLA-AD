"""E1. Fixed, equally exposed offline heads. Never pass target information to deployment."""
from protocol import *
from compare import targets
from roadset import init, mp, physical, raw, replay
import torch
from torch import nn
from collections import Counter

torch.set_num_threads(1)
arms = ["native", "within", "union", "shuffle"]
points = [0, 1, 2, 4, 8, 12, 16]
names = ["train", "dev", "hold"]
rows = sum([read(n) for n in names], [])
data = [bundle(n, i) for n in names for i in range(len(read(n)))]


def example(z):
    return np.r_[z["x"], z["p"][128].ravel()]


x = np.stack(list(map(example, data)))
p0 = np.stack([z["p"][128] for z in data])
tgt = np.stack([targets(z) for z in data])
ntrain = len(read("train"))
train = np.flatnonzero(tgt[:ntrain, 0] >= 0)
assert len(train) == 140
scale = np.array([1.5, 0.25, 0.025], dtype="f")
mu = x[train].mean(0)
std = x[train].std(0).clip(1e-3)
x = torch.tensor(((x - mu) / std).clip(-5, 5), dtype=torch.float32)


def assigned(seed):
    rng = np.random.default_rng(seed + 710)
    groups = defaultdict(list)
    result = tgt[:, 2].copy()
    for i in train:
        z = data[i]
        l, _ = classify(z)
        q = z["F"][:48] & z["same"][:48]
        k = (
            int(np.digitize(p0[i, -1, 2], [-0.2, 0.2])),
            int(z["v"] // 5),
            tuple(np.unique(l[:48][q])),
        )
        groups[k].append(i)
    for ids in groups.values():
        for i, j in zip(ids, rng.permutation(ids)):
            z = data[i]
            label = classify(data[j])[0][tgt[j, 2]]
            hit = np.flatnonzero(
                z["F"][:48] & z["same"][:48] & (classify(z)[0][:48] == label)
            )
            result[i] = hit[z["score"][hit, 0].argmax()]
    return result


def fit(ids, teacher, seed, marks):
    torch.manual_seed(7000 + seed)
    gen = np.random.default_rng(71200 + seed)
    head = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 24),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    opt = torch.optim.AdamW(
        head.parameters(), lr=0.003, weight_decay=0.0001, foreach=False
    )
    y = np.stack([data[i]["p"][teacher[i]] for i in ids])
    t = torch.as_tensor(((y - p0[ids]) / scale).reshape(-1, 24), dtype=torch.float32)
    predictions = []
    losses = []
    for step in range(max(marks) + 1):
        if step:
            shuffle = gen.permutation(len(ids))
            for a in range(0, len(ids), 16):
                j = shuffle[a : a + 16]
                loss = (head(x[ids[j]]) - t[j]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        if step in marks:
            with torch.no_grad():
                v = head(x).numpy().reshape(-1, 8, 3) * scale + p0
                losses.append(
                    np.linalg.norm(v[ids, :, :2] - y[:, :, :2], axis=-1).mean()
                )
                predictions.append(v)
    return np.stack(predictions), losses


def score(i):
    p = plans[:, i]
    z, c = physical(raw(rows[i]), p)
    import shapely as sh

    prog = sh.line_locate_point(c.centerline.linestring, sh.points(z["x"][..., :2]))
    label, _ = classify(dict(progress=prog - prog[:, :1], v=data[i]["v"]))
    assert label[0] == classify(data[i])[0][128]
    assert abs(z["score"][0] - data[i]["score"][128]).max() < 1e-5
    return np.column_stack([z["score"], z["path"], z["y"], label])


if __name__ == "__main__":
    start = time.monotonic()
    pred = []
    meta = []
    audit = []
    for seed in range(3):
        a = assigned(seed)
        audit.append(
            dict(
                seed=seed,
                eligible=len(train),
                swaps=int((a[train] != tgt[train, 2]).sum()),
            )
        )
        for name, teacher in zip(arms, [*tgt.T, a]):
            arr, loss = fit(train, teacher, seed, points)
            for step, plan, err in zip(points, arr, loss):
                pred.append(plan)
                meta.append(dict(seed=seed, arm=name, step=step, ade=err))
    small = np.array(
        [
            i
            for i in train
            if data[i]["valid"][tgt[i, 2]].all()
            and data[i]["score"][tgt[i, 2], 0] - data[i]["score"][128, 0] >= 0.02
        ][:8]
    )
    assert len(small) > 0
    arr, loss = fit(small, tgt[:, 2], 0, [0, 160])
    for step, plan, err in zip([0, 160], arr, loss):
        pred.append(plan)
        meta.append(dict(seed=0, arm="positive", step=step, ade=err))
    plans = np.stack(pred)
    assert np.isfinite(plans).all()
    init()
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        v = np.stack(pool.map(score, range(len(rows))), 1)
    np.savez(W / "heads_eval.npz", scores=v, tgt=tgt, small=small)
    put(W / "head_steps.json", meta)
    put(
        out / ("fit.json" if not (out / "fit.json").exists() else "repeat_fit.json"),
        dict(
            shuffle=audit, small=len(small), loss=loss, seconds=time.monotonic() - start
        ),
    )
    print(len(small), loss, v.shape)
