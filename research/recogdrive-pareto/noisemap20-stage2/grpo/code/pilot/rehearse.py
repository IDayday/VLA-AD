"""Matched extra imitation for a frozen-request D0 planner. Training arrays alone."""

import hashlib
import numpy as np
import torch
from pilot_data import P1, NAV
from parity import device
from curve import inputs
from intent_model import request


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Rehearsal:
    def __init__(self, reader, arm):
        assert arm in ("replay", "extra")
        d = P1 / "design"
        self.reader = reader
        rng = np.random.default_rng(9917107)
        eligible = reader.order[8192:12288]
        split = np.load(d / "split.npy")
        tr = np.flatnonzero(split == 0)
        assert (split[eligible] == 0).all()
        assert not set(eligible) & set(reader.order[:8192])
        col = np.searchsorted(tr, eligible)
        assert np.array_equal(tr[col], eligible)
        plans = np.load(d / "select19.npy", mmap_mode="r")[:50, col]
        labels = np.load(d / "label.npy")[plans]
        support = np.load(d / "support.npy")[eligible]
        assert support[np.arange(len(col))[None, :], labels].all()
        available = np.ones(len(col), dtype=bool)
        pick = []
        for b in range(32):
            for z in rng.permutation(np.repeat(np.arange(8), 2)):
                i = int(
                    rng.choice(np.flatnonzero(available & np.any(labels == z, axis=0)))
                )
                available[i] = False
                e = int(rng.choice(np.flatnonzero(labels[:, i] == z)))
                pick.append((i, e))
        idx, epochs = np.array(pick).T
        assert len(set(idx)) == 512
        natural = rng.integers(50, size=512)
        if arm == "extra":
            epochs = natural
        self.z = labels[epochs, idx].astype("int64").reshape(32, 16)
        self.pick = plans[epochs, idx].reshape(32, 16)
        self.locations = idx.reshape(32, 16) + 8192
        self.target = np.load(NAV / "plan.npy", mmap_mode="r")
        self.meta = dict(
            arm=arm,
            period=4,
            batches=32,
            batch=16,
            classes=np.bincount(self.z.ravel(), minlength=8).tolist(),
            paired_rows=sha(eligible[idx]),
            plans=sha(self.pick),
            labels=sha(self.z),
        )
        if arm == "replay":
            assert np.all(np.sort(self.z, axis=1) == np.repeat(np.arange(8), 2))
        assert (reader.seen[self.locations] > 0).all()
        assert np.isfinite(self.target[self.pick]).all()

    def examples(self, j):
        examples = [self.reader.read(int(k), 1) for k in self.locations[j]]
        x = device({k: torch.cat([f[k] for f in examples]) for k in examples[0]})
        data = inputs(x)
        data["action"] = torch.as_tensor(
            self.target[self.pick[j]], device="cuda", dtype=torch.float32
        )
        z = torch.as_tensor(self.z[j], device="cuda")
        return x, data, z

    def backward(self, h, params, step, coefficient):
        import time

        torch.cuda.synchronize()
        t = time.monotonic()
        old = [v.grad.detach().clone() if v.grad is not None else None for v in params]
        val = self.loss(h, step)
        (coefficient * val).backward()
        with torch.no_grad():
            x = []
            for p, o in zip(params, old):
                if p.grad is None:
                    assert o is None
                    continue
                if o is None:
                    o = torch.zeros_like(p.grad)
                d = p.grad - o
                x.append(
                    torch.stack([o.square().sum(), d.square().sum(), (o * d).sum()])
                )
            aa, bb, ab = torch.stack(x).sum(0).tolist()
            assert aa > 0 and bb > 0
            report = dict(
                sft_loss=float(val),
                rl_grad=aa**0.5,
                sft_grad=bb**0.5,
                cosine=ab / (aa * bb) ** 0.5,
            )
        torch.cuda.synchronize()
        report["sft_seconds"] = time.monotonic() - t
        return report

    def loss(self, h, step):
        assert step % 4 == 0 and 4 <= step <= 128
        j = step // 4 - 1
        x, ai, z = self.examples(j)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), request(z):
            torch.manual_seed(561940 + j)
            out = h(x["last_hidden_state"], ai)
        a = out["loss"]
        assert a.numel() == 1 and torch.isfinite(a)
        torch.testing.assert_close(a, out["diffusion_loss"])
        return a


if __name__ == "__main__":
    from pilot_data import Reader

    r = Reader()
    a, b = [Rehearsal(r, m) for m in ("extra", "replay")]
    assert a.meta["paired_rows"] == b.meta["paired_rows"]
    print(a.meta, b.meta)
    print("changed labels", int((a.z != b.z).sum()))
