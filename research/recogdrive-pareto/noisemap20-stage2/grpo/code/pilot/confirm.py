"""Blind deployment check in 620 further frames. Each call generates exactly one plan."""

import argparse
import json
import os
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
from export_bridge import file_sha
from contrasts import intervals

ROOT = Path(os.environ["P1"])
KEYS = (6517, 6521, 6529, 6539)
NAMES = ("original", "MatchFloor", "FullFP", "MatchOnly", "A", "B")


def generate(root, rank, world, small=False):
    import torch
    import curve
    from matched import rules
    from progress import choose
    from solo import load_readouts
    from intent_model import create, request
    from extension_bank import extra
    from pilot_eval import resolve
    from contextlib import nullcontext
    from unittest.mock import patch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    ids = extra()[rank::world]
    if small:
        ids = ids[:2]
    folder = root / "confirm"
    folder.mkdir(exist_ok=True)
    dest = folder / ("probe.npz" if small else f"part{rank}.npz")
    if dest.exists():
        with np.load(dest) as d:
            assert d["code"] == file_sha(Path(__file__))
            np.testing.assert_array_equal(d["ids"], ids)
        return
    prior = json.loads(
        (Path(os.environ["QROOT"]) / "matched/50/verified.json").read_bytes()
    )["full"]
    models = {}
    weights = []
    for k in ("D0", "A", "B"):
        ck, sha = resolve(root, k, 128)
        weights.append(sha)
        a = create(k, "stage2")
        s = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
        if k == "D0":
            src, digest = resolve(root, k, 0)
            assert prior["archive"] == digest
            before = torch.load(src, map_location="cpu", weights_only=False)[
                "state_dict"
            ]
            assert all(
                torch.equal(s[n], v)
                for n, v in before.items()
                if n.startswith("agent.action_head.route.")
            )
            del before
        a.load_state_dict(
            {n.removeprefix("agent."): v for n, v in s.items()}, strict=True
        )
        del s
        a.cuda().eval()
        h = a.action_head
        h._init_stage3_runtime(h.config.grpo_cfg)
        assert (
            h.eval_randn_clip_value == 1 and h.eval_min_sampling_denoising_std == 1e-4
        )
        models[k] = a
    readouts = [
        load_readouts(folder, prior["frozen"])
        for folder in (ROOT / "matched-value/50", ROOT / "route-value/50/full")
    ]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    decisions = []
    preds = []
    times = []

    def decision(x, arm):
        if arm in ("A", "B"):
            return -1
        a = models["D0"]
        if arm == "original":
            return int(curve.route(a, x).argmax(1))
        values = []

        def save(_, v):
            values.append(v[0])

        layer = a.action_head.route
        with (
            layer.register_forward_pre_hook(save),
            layer[-1].register_forward_pre_hook(save),
        ):
            p = curve.route(a, x).softmax(1)
        obs = torch.cat([*values, p], 1).float().cpu()
        assert obs.shape == (1, 1760)
        which = int(arm == "FullFP")
        y = (
            torch.stack(
                [f(((obs - m) / s).clip(-6.0, 6.0)) for f, m, s in readouts[which]]
            )
            .mean(0)
            .numpy()
        )
        if which:
            return int(choose(y, p.cpu().numpy())[0])
        return int(rules(y, p.cpu().numpy())[0, 1 if arm == "MatchFloor" else 2])

    t = time.monotonic()
    with torch.no_grad():
        for j, i in enumerate(ids):
            token = str(tokens[i])
            x = curve.read(int(i), token)
            tape = [
                torch.tensor(
                    curve.rng(token, k, "matched-confirm").standard_normal(
                        (6, 1, 8, 3)
                    ),
                    device="cuda",
                    dtype=torch.float32,
                )
                for k in KEYS
            ]
            picks = []
            points = []
            cost = []
            for arm in NAMES:
                h = models.get(arm, models["D0"]).action_head
                torch.cuda.synchronize()
                begin = time.perf_counter()
                z = decision(x, arm)
                torch.cuda.synchronize()
                start = time.perf_counter()
                picks.append(z)
                out = []
                for e in tape:
                    it = iter(e[1:].unbind(0))
                    with (
                        request(torch.tensor([z], device="cuda"))
                        if z >= 0
                        else nullcontext(),
                        patch.object(
                            torch, "randn_like", side_effect=lambda _: next(it).clone()
                        ) as count,
                    ):
                        plan = h.get_action(
                            x["last_hidden_state"],
                            curve.inputs(x),
                            init_actions=e[0].clone(),
                        ).pred_traj
                    assert plan.shape == (1, 8, 3) and count.call_count == 5
                    out.append(plan[0].cpu().numpy())
                cost.append([start - begin, (time.perf_counter() - start) / len(tape)])
                points.append(out)
            assert np.isfinite(points).all()
            for a in range(4):
                for b in range(a):
                    if picks[a] == picks[b]:
                        np.testing.assert_allclose(
                            points[a], points[b], rtol=1.0e-6, atol=1.0e-5
                        )
            decisions.append(picks)
            preds.append(points)
            times.append(cost)
            if j % 32 == 0:
                print(rank, j, round(time.monotonic() - t, 2), flush=True)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            ids=ids,
            weights=weights,
            z=decisions,
            p=preds,
            timing=times,
            keys=KEYS,
            names=NAMES,
            code=file_sha(Path(__file__)),
            world=world,
        )
    dest.with_suffix(".tmp").replace(dest)
    print(
        rank,
        len(ids),
        len(ids) * len(KEYS) * len(NAMES),
        round(time.monotonic() - t, 2),
    )


def evaluate(root, world, workers):
    from label import execute, replay
    from extension_bank import extra

    folder = root / "confirm"
    ids = extra()
    parts = []
    sources = []
    for rank in range(world):
        f = folder / f"part{rank}.npz"
        with np.load(f) as d:
            assert d["code"] == file_sha(Path(__file__)) and d["world"] == world
            np.testing.assert_array_equal(d["ids"], ids[rank::world])
            np.testing.assert_array_equal(d["keys"], KEYS)
            np.testing.assert_array_equal(d["names"], NAMES)
            parts.append(dict(d))
        sources.append(file_sha(f))
    assert len({tuple(d["weights"]) for d in parts}) == 1

    def join(k):
        return np.concatenate([d[k] for d in parts])

    order = join("ids").argsort()
    z = join("z")[order]
    p = join("p")[order]
    idx = join("ids")[order]
    timing = np.concatenate([d["timing"][1:] for d in parts])
    assert p.shape == (620, 6, 4, 8, 3) and z.shape == (620, 6)
    with mp.get_context("fork").Pool(workers, initializer=replay.init) as pool:
        raw = np.stack(
            pool.map(execute, zip(idx, p.reshape(620, 24, 8, 3)), chunksize=1)
        ).reshape(620, 6, 4, 9)
    np.savez(folder / "replayed.npz", ids=idx, z=z, s=raw)
    g = np.load(ROOT / "design/group.npy")[idx]
    assert len(set(g)) == 31
    ci, _ = intervals(g)
    stats = {}
    means = {}
    lat = {}
    for i, k in enumerate(NAMES):
        v, nc, dac, ep, ttc, co, ddc, ok, y = np.moveaxis(raw[:, i], -1, 0)
        np.testing.assert_array_equal(
            ok, (raw[:, i, :, [1, 2, 4, 5, 6]] >= 0.999999).all(0)
        )
        row = dict(
            PDMS=v,
            F=ok,
            R=v * ok,
            progress=ep,
            NC=nc,
            DAC=dac,
            TTC=ttc,
            comfort=co,
            DDC=ddc,
        )
        if i < 4:
            assert np.isin(z[:, i], np.arange(8)).all()
            match = z[:, i, None] == y
            row.update(M=match * ok, MR=match * v * ok, match=match)
        stats[k] = row
        means[k] = {name: ci(val) for name, val in row.items()}
        lat[k] = np.quantile(1000 * timing[:, i], [0.5, 0.9], axis=0).tolist()
    pairs = {}
    for k in NAMES[:4]:
        for ref in ("original", "A", "B", "FullFP"):
            if k == ref:
                continue
            d = {
                m: ci(v.astype(float) - stats[ref][m])
                for m, v in stats[k].items()
                if m in stats[ref]
            }
            if ref in NAMES[:4]:
                d["switch"] = ci(z[:, NAMES.index(k)] != z[:, NAMES.index(ref)])
            pairs[k + "_vs_" + ref] = d
    out = dict(
        code=file_sha(Path(__file__)),
        protocol=file_sha(Path(__file__).with_name("confirm.md")),
        frames=620,
        logs=31,
        keys=KEYS,
        calls=620 * 6 * 4,
        shards=sources,
        replay=file_sha(folder / "replayed.npz"),
        weights=parts[0]["weights"].tolist(),
        stats=means,
        pairs=pairs,
        elapsed_ms=lat,
    )
    (folder / "report.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        {k: np.round(v, 3).tolist() for k, v in pairs["MatchFloor_vs_original"].items()}
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("world", type=int)
    a.add_argument("--rank", type=int)
    a.add_argument("--workers", type=int, default=14)
    a.add_argument("--probe", action="store_true")
    arg = a.parse_args()
    if arg.rank is not None:
        generate(arg.root, arg.rank, arg.world, arg.probe)
    else:
        evaluate(arg.root, arg.world, arg.workers)
