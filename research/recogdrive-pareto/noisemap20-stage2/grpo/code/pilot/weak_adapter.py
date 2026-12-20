"""Reproduce the older status-encoder adapter and audit its shared-noise contrasts."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from export_bridge import file_sha
from weak_chain import frozen, draw, read
from dit import Adapter


def verify(raw, proxy, means, chain, std):
    # Independent host computation of the training surrogate on the recorded transitions.
    y = chain[:, :, 1:].astype(float)
    sigma = np.maximum(std.astype(float), 0.1)
    ln = -0.5 * np.square((y - means) / sigma) - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    delta = np.abs(ln - proxy)
    assert delta.max() < 1.0e-4
    np.testing.assert_array_equal(raw[:, :, 0], chain[:, :, 0])
    return float(delta.max())


@contextlib.contextmanager
def conditioned(h, delta):
    record = []

    def add(module, args, out):
        assert delta.shape == out.shape
        record.append(len(out))
        return out + delta.to(out)

    with contextlib.ExitStack() as st:
        for m in (h, h.old_policy):
            st.enter_context(m.ego_status_encoder.register_forward_hook(add))
        yield record


@torch.inference_mode()
def run(actor, adapter, root, n):
    out = root / "weak"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    h, _ = frozen(actor)
    aux = Adapter(h)
    aux.load_state_dict(
        torch.load(adapter, map_location="cpu", weights_only=True), strict=True
    )
    aux.eval().requires_grad_(False)
    assert sum(p.numel() for p in aux.parameters()) == 25536
    label = torch.eye(8, device="cuda").repeat(2, 1)
    d = Path(os.environ["P1"]) / "design"
    split = np.load(d / "split.npy")
    rows = np.random.default_rng(758013).permutation(np.flatnonzero(split == 0))[:n]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    errors = {}
    records = []
    for j, i in enumerate(rows):
        x = read(i, str(tokens[i]))
        eps = np.random.default_rng([590128, j]).standard_normal(
            (16, 6, 8, 3), dtype=np.float32
        )
        noise = torch.tensor(eps[[0] * 8 + [8] * 8], device="cuda")
        block = {"raw": noise.cpu().numpy()}
        with conditioned(h, aux(label)) as obs:
            for k, deploy in [("learn", False), ("deploy", True)]:
                result, check = draw(h, x, noise, deploy)
                block.update({k + "_" + t: v for t, v in result.items()})
                for a, v in check.items():
                    errors[k + "_" + a] = max(v, errors.get(k + "_" + a, 0))
            assert obs == [16] * 6, obs
        records.append(block)
        if j % 16 == 15:
            print("checked", j + 1, flush=True)
    data = {k: np.stack([v[k] for v in records]) for k in records[0]}
    archive = out / f"adapter-{n}.npz"
    with archive.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **data)
    archive.with_suffix(".tmp").replace(archive)
    result = dict(
        checks=errors,
        actor=file_sha(actor),
        adapter=file_sha(adapter),
        trace=file_sha(archive),
        frames=n,
        group=16,
        keys=2,
    )
    with np.load(out / f"trace-{n}.npz") as base:
        for name, v in (("C2", base), ("conditioned", data)):
            result[name + "_logp_error"] = verify(
                v["raw"],
                v["learn_proxy"],
                v["learn_means"],
                v["learn_chain"],
                v["learn_raw_sd"],
            )
        for k in ("deploy", "learn"):
            p = data[k + "_plans"].reshape(n, 2, 8, 8, 3)
            ref = base[k + "_plans"][:, [0, 8]]
            u, v = np.triu_indices(8, 1)
            diff = np.linalg.norm(p[:, :, u, :, :2] - p[:, :, v, :, :2], axis=-1).max(
                -1
            )
            neutral = np.linalg.norm(p[..., :2] - ref[:, :, None, :, :2], axis=-1).max(
                -1
            )
            result[k] = dict(
                reach=[float(v) for v in np.quantile(diff, [0.25, 0.5, 0.75])],
                above_quarter=float((diff > 0.25).mean()),
                above_one=float((diff > 1.0).mean()),
                median_from_unconditioned=float(np.median(neutral)),
            )
    (out / f"conditioned-{n}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(
        "validated", n, result["conditioned_logp_error"], result["deploy"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=64)
    opt = p.parse_args()
    run(opt.actor, opt.adapter, opt.root, opt.n)
