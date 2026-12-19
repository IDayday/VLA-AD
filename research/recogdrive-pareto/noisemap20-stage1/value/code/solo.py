"""Pair two one-call deployments with identical independent solo noise across all denoising transitions."""
from pathlib import Path
import torch, numpy as np, os, time, argparse, json
from unittest.mock import patch
from extract import sample, checkpoint, device, write
from curve import read, inputs, route, rng
from intent_model import request
from fit_value import SEEDS, Readout, digest


def load_readouts(folder, sha):
    record = json.loads((folder / "fit.json").read_text())
    assert record["generator"] == sha
    members = []
    for seed, r in zip(SEEDS, record["seeds"]):
        path = folder / f"readout-{seed}.pt"
        assert r["weights"] == digest(path)
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert ck["seed"] == seed and ck["generator"] == sha
        model = Readout()
        model.load_state_dict(ck["model"], strict=True)
        members.append((model.eval(), ck["mean"], ck["sd"]))
    return members


def decide(a, x, heads, use_progress):
    from progress import choose

    features = []

    def save(_, v):
        features.append(v[0].detach())

    layer = a.action_head.route
    with layer.register_forward_pre_hook(save), layer[-1].register_forward_pre_hook(
        save
    ):
        p = route(a, x).softmax(1)
    assert len(features) == 2
    obs = torch.cat([*features, p], 1).float().cpu()
    assert obs.shape == (1, 1760)
    value = torch.stack(
        [head(((obs - mu) / sd).clip(-6.0, 6.0)) for head, mu, sd in heads]
    ).mean(0)
    q = (
        int(choose(value.numpy(), p.detach().cpu().numpy())[0])
        if use_progress
        else int(value[0, :, 0].argmax())
    )
    return int(p[0].argmax()), q, value[0].numpy()


def solve(a, x, eps, z):
    draws = iter(eps[1:].unbind(0))
    q = torch.tensor([z], device=eps.device, dtype=torch.long)
    with request(q), patch.object(
        torch, "randn_like", side_effect=lambda _: next(draws).clone()
    ) as f:
        plan = a.action_head.get_action(
            x["last_hidden_state"], inputs(x), init_actions=eps[0].clone()
        ).pred_traj
    assert f.call_count == 5 and plan.shape == (1, 8, 3)
    return plan[0].float().cpu().numpy()


@torch.inference_mode()
def run(args):
    device()
    torch.set_num_threads(1)
    tokens, _, held = sample()
    hist = np.load(Path(os.environ["NAV8"]) / "split.npy")
    selected = held[hist[held] == 2]
    assert len(selected) == 320
    rows = selected[args.rank :: args.world]
    out = args.out
    dest = out / "progress" if args.progress else out
    dest.mkdir(exist_ok=True)
    target = dest / f"solo-{args.rank}.npz"
    a, h = checkpoint(args.model, args.epoch)
    heads = load_readouts(out, h)
    if target.exists():
        with np.load(target) as f:
            assert h == f["sha"].item() and np.array_equal(rows, f["row"])
        return
    plans = []
    pairs = []
    val = []
    t0 = time.monotonic()
    for i in rows:
        token = str(tokens[i])
        x = read(i, token)
        eps = torch.as_tensor(
            rng(token, 91, "solo").standard_normal((6, 1, 8, 3)),
            device="cuda",
            dtype=torch.float32,
        )
        # No scores, labels or other candidates are visible in this branch.
        original, learned, v = decide(a, x, heads, args.progress)
        y = solve(a, x, eps, learned)
        base = solve(a, x, eps, original)
        if learned == original:
            np.testing.assert_allclose(y, base, atol=1.0e-5)
        plans.append([base, y])
        pairs.append([original, learned])
        val.append(v)
    assert np.isfinite(plans).all()
    write(
        target,
        row=rows,
        sha=h,
        plans=np.stack(plans),
        choices=np.array(pairs),
        value=np.stack(val),
    )
    print(
        args.model,
        len(rows),
        round(time.monotonic() - t0, 2),
        torch.cuda.max_memory_allocated(),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("out", type=Path)
    ap.add_argument("model", choices=["full", "high"])
    ap.add_argument("epoch", type=int)
    ap.add_argument("rank", type=int)
    ap.add_argument("world", type=int)
    run(ap.parse_args())
