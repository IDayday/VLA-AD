"""Run unchanged Stage 2 controls. VR uses its original D0 probabilities only for random allocation."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import curve
from intent_model import create
from pilot_eval import resolve
from export_bridge import file_sha


def load(root, arm, step):
    path, sha = resolve(root, arm, step)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    conditional = arm not in ("A", "B")
    basis = None
    if arm == "VR":
        # Utility logits have no probability interpretation. Replay D0's original assignment here.
        raw, basis = resolve(root, "D0", 0)
        init = torch.load(raw, map_location="cpu", weights_only=False)["state_dict"]
        for k in state:
            if k.startswith("agent.action_head.route."):
                if ".3." not in k:
                    assert torch.equal(state[k], init[k])
                state[k] = init[k]
    agent = create("D0" if conditional else arm, "stage2")
    agent.load_state_dict(
        {k.removeprefix("agent."): v for k, v in state.items()}, strict=True
    )
    return agent.cuda().eval(), sha, basis


@torch.inference_mode()
def run(args, subdir="pools"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokens, parts = curve.cohort()
    for tag in args.tags:
        arm, step = tag.split("-")
        dst = args.root / subdir / tag
        dst.mkdir(parents=True, exist_ok=True)
        a, sha, basis = load(args.root, arm, int(step))
        for r in range(args.rank, 16, args.world):
            tm = time.monotonic()
            file = dst / f"{r}.npz"
            if file.exists():
                with np.load(file) as prev:
                    assert prev["sha"] == sha and prev["limit"] == 64
                continue
            entries = []
            for k, (i, fold, turn) in enumerate(parts[r::16]):
                t = str(tokens[i])
                p, pi = curve.run(
                    a, curve.read(i, t), t, [43] if fold == 1 else [91, 137], 64, k == 0
                )
                if fold == 1:
                    p = np.concatenate([p[:8], p[:8], p[8:]])
                entries.append((i, fold, turn, p, pi))
            buf = dict(
                zip(["row", "fold", "turn", "p", "pi"], map(np.stack, zip(*entries)))
            )
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    **buf,
                    sha=sha,
                    code=file_sha(Path(__file__)),
                    router=basis or sha,
                    limit=64,
                )
            file.with_suffix(".tmp").replace(file)
            print(tag, r, round(time.monotonic() - tm, 2), flush=True)
        del a


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    p.add_argument("tags", nargs="+")
    run(p.parse_args())
