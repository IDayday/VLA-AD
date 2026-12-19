"""Full V1 S0 evaluation. One seed and one autonomous plan per frame."""
from pathlib import Path
import os, hashlib, sys, json, time, torch, pickle, lzma, numpy as np
from multiprocessing import get_context
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from intent_model import create, request, route
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
import argparse

p = argparse.ArgumentParser()
p.add_argument("arm")
p.add_argument("model")
p.add_argument("out", type=Path)
p.add_argument("--rank", type=int, required=True)
p.add_argument("--world", type=int, default=16)
args = p.parse_args()
root = Path(os.environ["BANK_ROOT"])
cache = root / "cache17e"
test = json.loads((root / "meta/test_s0.json").read_text())
hashes = json.loads((cache / "verified.json").read_text())
assert (
    hashes["complete"]
    and hashes["exact"]
    and hashes["maximum"] == 0
    and len(test) == 12146
)
if int(np.__version__.split(".")[0]) == 1:
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


def init():
    global sampling, sim, scorer
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    sim = PDMSimulator(sampling)
    scorer = PDMScorer(sampling)


def get(path):
    for n in range(6):
        try:
            return path.read_bytes()
        except OSError:
            if n == 5:
                raise
            time.sleep(1 + n)


def score(t):
    j, plan = t
    r = test[j]
    f = (
        Path(os.environ["METRIC_ROOT"])
        / "metric_cache"
        / r["log"]
        / "unknown"
        / r["token"]
        / "metric_cache.pkl"
    )
    c = pickle.loads(lzma.decompress(get(f)))
    m = asdict(pdm_score(c, Trajectory(plan), sampling, sim, scorer))
    return j, m


def read(i):
    import io

    f = get(cache / "reconstructed" / f"b{i}.pt")
    assert hashlib.sha256(f).hexdigest() == hashes["files"][str(i)]
    x = torch.load(io.BytesIO(f), weights_only=True, map_location="cpu")
    assert x["tokens"] == [row["token"] for row in test[i : i + 32]]
    return x


@torch.no_grad()
def main():
    rank = args.rank
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"scores-{rank}.json"
    if dest.exists():
        raise FileExistsError(dest)
    chunks = list(range(0, len(test), 32))[rank :: args.world]
    start = time.monotonic()
    jobs = []
    with get_context("fork").Pool(4, initializer=init) as pool, ThreadPoolExecutor(
        2
    ) as reader:
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        futures = {i: reader.submit(read, i) for i in chunks[:2]}
        actor = create(args.arm, "il" if args.model == "il" else "stage2")
        if args.model != "il":
            ck = torch.load(args.model, weights_only=False, map_location="cpu")
            actor.load_state_dict(
                {k.removeprefix("agent."): v for k, v in ck["state_dict"].items()},
                strict=True,
            )
        actor.cuda().eval()
        for idx, base in enumerate(chunks):
            data = futures.pop(base).result()
            if idx + 2 < len(chunks):
                futures[chunks[idx + 2]] = reader.submit(read, chunks[idx + 2])
            for n, t in enumerate(data["tokens"]):
                i = base + n
                state = data["x"][n : n + 1].float().cuda()
                f = dict(
                    last_hidden_state=data["h"][n : n + 1].float().cuda(),
                    history_trajectory=state[:, 8:20].reshape(1, 4, 3),
                    status_feature=state[:, :8],
                    high_command_one_hot=state[:, :4],
                    valid_len=torch.tensor([2800], device="cuda"),
                )
                z = (
                    route(actor, f).argmax(1)
                    if hasattr(actor.action_head, "route")
                    else None
                )
                torch.manual_seed(test[i]["seed"])
                with request(z):
                    plan = actor(f)["pred_traj"][0].cpu().numpy()
                assert plan.shape == (8, 3) and np.isfinite(plan).all()
                jobs.append(pool.apply_async(score, ((i, plan),)))
            if idx % 4 == 0:
                print(rank, len(jobs), round(time.monotonic() - start, 1), flush=True)
        s = [a.get() for a in jobs]
    dest.with_suffix(".tmp").write_text(json.dumps(s, allow_nan=False))
    dest.with_suffix(".tmp").replace(dest)
    print(rank, len(s), "complete", time.monotonic() - start)


if __name__ == "__main__":
    main()
