"""Re-fit the study's prescribed VR using the current frozen policy at the fixed endpoint."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from export_bridge import file_sha
import value_head as v


def run(stage, root, rank, world, workers):
    import torch

    work = root / "refresh"
    work.mkdir(parents=True, exist_ok=True)
    src = root / "train/VR/step128.ckpt"
    sha = file_sha(src)
    assert sha == json.loads((src.parent / "metrics128.json").read_text())["weights"]
    arg = SimpleNamespace(
        work=work,
        arm="D0",
        epoch=50,
        seed=19,
        n=2048,
        draws=2,
        selection_seed=1729,
        start=409,
        workers=workers,
        target="R",
        alpha=0.1,
    )
    ids = v.checked_rows(Path(os.environ["P1"]) / "design", 2048, 1729)
    state = torch.load(src, map_location="cpu", weights_only=False)["state_dict"]
    if stage == "collect":
        from intent_model import create
        import curve

        dest = work / f"queries-{rank}.npz"
        if dest.exists():
            with np.load(dest) as f:
                assert f["sha"] == sha and np.array_equal(f["ids"], ids[rank::world])
            return
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        a = create("D0", "stage2")
        a.load_state_dict(
            {k.removeprefix("agent."): val for k, val in state.items()}, strict=True
        )
        a.cuda().eval()
        t = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
        features = []
        plans = []

        def grab(_, inputs):
            features.append(inputs[0].detach().float().cpu().numpy().copy())

        with torch.no_grad(), a.action_head.route[3].register_forward_pre_hook(grab):
            for j, i in enumerate(ids[rank::world]):
                tok = str(t[i])
                p, _ = curve.run(a, curve.read(i, tok), tok, [409, 410], 0, j == 0)
                assert len(p) == 17 and j + 1 == len(features)
                plans.append(p[:16])
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                ids=ids[rank::world],
                sha=sha,
                plans=np.stack(plans),
                hidden=np.concatenate(features),
            )
        dest.with_suffix(".tmp").replace(dest)
        print(rank, len(plans), flush=True)
    elif stage == "join":
        parts = []
        for r in range(world):
            with np.load(work / f"queries-{r}.npz") as f:
                assert f["sha"] == sha
                np.testing.assert_array_equal(f["ids"], ids[r::world])
                parts.append((np.arange(r, len(ids), world), f["hidden"], f["plans"]))
        seq, h, p = map(np.concatenate, zip(*parts))
        sel = seq.argsort()
        assert h.shape == (2048, 192) and p.shape == (2048, 16, 8, 3)
        if not (work / "proposals.npz").exists():
            with (work / "proposals.npz").open("xb") as f:
                np.savez(
                    f,
                    meta=json.dumps(v.meta(arg)),
                    sha=sha,
                    ids=ids,
                    hidden=h[sel],
                    plans=p[sel],
                )
        if not (work / "returns.npz").exists():
            v.score(arg)
        import score_curve as sc
        from original import original
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
            s, f, y = original(pool, ids, p[sel])
        with np.load(work / "returns.npz") as check:
            np.testing.assert_array_equal(f, check["F"].reshape(f.shape))
            np.testing.assert_array_equal(y, check["executed"].reshape(y.shape))
            err = float(np.max(np.abs(s - check["scores"].reshape(s.shape))))
            assert err < 1e-5

        def precise(args):
            assert args is arg
            return state, sha

        if not (work / "fit-R.ckpt").exists():
            with patch.object(v, "load_state", precise):
                v.fit(arg)
        tgt = work / "fit-R.ckpt"
        new = torch.load(tgt, map_location="cpu", weights_only=False)["state_dict"]
        changed = sorted(k for k in state if not torch.equal(state[k], new[k]))
        assert changed == [
            "agent.action_head.route.3.bias",
            "agent.action_head.route.3.weight",
        ]
        info = dict(
            arm="VR",
            sft_epoch=50,
            rl_step=128,
            rows=2048,
            keys=[409, 410],
            draws=32768,
            audit_replay=32768,
            max_error=err,
            source=sha,
            weights=file_sha(tgt),
            changed=changed,
            inputs=file_sha(work / "proposals.npz"),
            outcomes=file_sha(work / "returns.npz"),
        )
        (work / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["collect", "join"])
    p.add_argument("root", type=Path)
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--workers", type=int, default=18)
    opt = p.parse_args()
    run(opt.stage, opt.root, opt.rank, opt.world, opt.workers)
