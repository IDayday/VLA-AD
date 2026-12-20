"""Reindex the local SFT feature store without copying it. All orders stay in the private environment."""

import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from pilot_data import P1, TOKENS, ITEM
from intent_model import route
from solo import load_readouts, decide

EPOCH_STEPS = 1202
BATCH = 64
TRAIN = 85109
FIT = 8192
CHECKS = (0, 32, 64, 128, 300, 600, 900, 1202, 1402, 1602, 2404, 3606, 3806, 4006)
PRIMARY = 1202
FINAL = 3 * EPOCH_STEPS


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def order():
    d = P1 / "design"
    split = np.load(d / "split.npy")
    group = np.load(d / "group.npy")
    tr = np.flatnonzero(split == 0)
    assert len(tr) == TRAIN and len(split) == len(TOKENS) == 103288
    assert not set(group[tr]) & set(group[split == 1])
    fit = np.random.default_rng(416019).choice(tr, FIT, replace=False)
    rest = np.setdiff1d(tr, fit)
    need = EPOCH_STEPS * BATCH
    assert need == len(rest) + 11
    seq = []
    for j in range(4):
        perm = np.random.default_rng([472093, j]).permutation(rest)
        seq.append(np.resize(perm, need))
    rows = np.concatenate(seq)[: CHECKS[-1] * BATCH]
    assert not set(rows) & set(fit) and np.all(split[rows] == 0)
    return rows, fit


class LocalReader:
    def __init__(self):
        self.order, self.fit = order()
        local = Path(os.environ["FEATURE_LOCAL"])
        assert (local / "complete").read_text() == digest(TOKENS)
        assert (local / "vision.dat").stat().st_size == ITEM * len(TOKENS)
        assert np.memmap(
            local / "done.dat", mode="r", dtype="u1", shape=(len(TOKENS),)
        ).all()
        self.vision = np.memmap(
            local / "vision.dat",
            mode="r",
            dtype="uint16",
            shape=(len(TOKENS), 2800, 1536),
        )
        self.small = np.memmap(
            local / "small.dat", mode="r", dtype="float32", shape=(len(TOKENS), 24)
        )

    def read(self, j, n=2):
        rows = self.order[j : j + n]
        assert len(rows) == n
        s = torch.from_numpy(self.small[rows])
        v = torch.from_numpy(self.vision[rows]).view(torch.bfloat16)
        return dict(
            last_hidden_state=v,
            history_trajectory=s[:, :12].reshape(n, 4, 3),
            high_command_one_hot=s[:, 12:16],
            status_feature=s[:, 16:],
            valid_len=torch.full((n,), 2800, dtype=torch.long),
        )


def selector(root, epoch, fit):
    data = json.loads((root / "fit.json").read_bytes())
    assert data["split"] == [6546, 1646, 512] and data["logs"] == [81, 20, 25]
    assert data["generator"] == hash_file(P1 / f"formal/D0-19/epoch{epoch}.ckpt")
    ids = []
    for i in range(16):
        with np.load(root / f"train-{i}.npz") as part:
            ids.extend(part["row"].tolist())
            assert part["sha"] == data["generator"]
    assert len(ids) == len(set(ids)) == FIT
    np.testing.assert_array_equal(np.sort(fit), np.sort(ids))
    members = load_readouts(root, data["generator"])
    return members, dict(
        generator=data["generator"],
        fit=digest(fit),
        readouts=[r["weights"] for r in data["seeds"]],
    )


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for part in iter(lambda: file.read(1 << 21), b""):
            h.update(part)
    return h.hexdigest()


class FrozenRequests:
    def __init__(self, arm, heads):
        self.name = arm
        self.heads = heads
        self.count = 0
        self.observed = 0
        self.matched = 0
        self.wanted = []
        self.base = []
        assert (heads is not None) == (arm == "FullR")

    @torch.no_grad()
    def __call__(self, agent, x):
        b = len(x["last_hidden_state"])
        assert b == 2
        self.count += b
        self.observed += b
        if self.name in ("A", "B"):
            assert not hasattr(agent.action_head, "route")
            return None
        obs = []

        def hook(_, v):
            obs.append(v[0].detach())

        layer = agent.action_head.route
        with (
            layer.register_forward_pre_hook(hook),
            layer[-1].register_forward_pre_hook(hook),
        ):
            p = route(agent, x).softmax(1)
        assert len(obs) == 2
        native = p.argmax(1)
        if self.heads is not None:
            u = torch.cat([*obs, p], 1).float().cpu()
            pred = torch.stack(
                [head(((u - mu) / sd).clip(-6, 6)) for head, mu, sd in self.heads]
            ).mean(0)
            request = pred[:, :, 0].argmax(1).to(native.device)
            if self.observed <= 4 or self.observed % 1024 == 0:
                for j in range(b):
                    row = {k: v[j : j + 1] for k, v in x.items()}
                    a, z, y = decide(agent, row, self.heads, False)
                    assert a == native[j].item() and z == request[j].item()
                    np.testing.assert_allclose(y, pred[j].numpy(), atol=4e-6, rtol=0)
                    self.matched += 1
        else:
            request = native
        self.base.append(native)
        self.wanted.append(request)
        return request

    def finish(self):
        assert self.count == 64
        z = (
            torch.cat(self.wanted).cpu().numpy().astype("i1")
            if self.wanted
            else np.full(64, -1, dtype="i1")
        )
        raw = torch.cat(self.base).cpu().numpy().astype("i1") if self.base else z
        self.count = 0
        self.base.clear()
        self.wanted.clear()
        n = self.matched
        self.matched = 0
        return dict(
            native=digest(raw),
            requests=digest(z),
            switches=int(np.sum(raw != z)),
            direct_checks=n,
            histogram=np.bincount(z[z >= 0], minlength=8).tolist(),
        )


if __name__ == "__main__":
    rows, fit = order()
    print(len(rows), len(set(rows)), digest(rows), len(fit), digest(fit))
