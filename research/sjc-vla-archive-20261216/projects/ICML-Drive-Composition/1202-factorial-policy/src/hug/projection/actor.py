"""Compose two frozen Qwen-Drive planning heads on one causal HUGSIM observation."""
from contextlib import ExitStack
from hashlib import sha256
from multiprocessing.connection import Connection
from pathlib import Path
import json
import sys
from time import perf_counter
import traceback

import torch

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC), "/mnt/workspace/Qwen-Drive/1126-batch1-baseline/code"]
from audit import RecordedPolicy
from hugsim_actor import History
from project import submitted, twist


def serve(pipe):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("One visible accelerator required per HUGSIM actor")
    prop = torch.cuda.get_device_properties(0)
    policy = RecordedPolicy("il", both=True)
    pipe.send(dict(status="READY", device=prop.name, uuid=str(prop.uuid)))
    history = None
    with ExitStack() as output:
        while True:
            kind, *args = pipe.recv()
            if kind == "QUIT":
                return
            if kind == "BEGIN":
                output.close()
                session_seed, arm, directory = args
                history = History()
                index = 0
                trace = output.enter_context((Path(directory) / "factor-plans.jsonl").open("x"))
                pipe.send(dict(status="BEGIN", session_seed=session_seed))
                continue
            if kind == "END":
                output.close()
                history = None
                pipe.send(dict(status="END"))
                continue
            if kind != "STEP" or history is None:
                raise ValueError(f"Unexpected HUGSIM command {kind}")
            started = perf_counter()
            cameras, ego = args
            if set(ego) != {"ego_box", "timestamp", "ego_velo", "accelerate", "command"}:
                raise RuntimeError("Unexpected HUGSIM input fields")
            scene = history.scene(cameras, ego)
            seed = session_seed + index
            answers, _ = policy.recorded(scene, (seed,))
            a, turn = answers["il", seed]
            b, other = answers["rl", seed]
            shared = ("processed_input_sha256", "expert_noise_sha256", "closed_assistant_token_ids")
            if any(turn[key] != other[key] for key in shared):
                raise RuntimeError("The heads received different observations, reasoning or noise")
            current_twist = twist(scene)
            control = submitted(a, b, current_twist, arm)
            row = dict(step=index, seed=seed, t_us=int(scene.token), arm=arm, il=a.tolist(),
                       rl=b.tolist(), submitted=control.tolist(), twist=current_twist.tolist(),
                       ego_speed=float(ego["ego_velo"]), ego_accel=float(ego["accelerate"]),
                       nav_command=int(scene.nav_command), compute_ms=(perf_counter()-started)*1000,
                       input_sha256=turn["processed_input_sha256"], noise_sha256=turn["expert_noise_sha256"],
                       reasoning_sha256=sha256(json.dumps(turn["closed_assistant_token_ids"]).encode()).hexdigest())
            trace.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            trace.flush()
            pipe.send(dict(status="STEP", plan=control, choice=0, candidate_count=2,
                           inference_seed=seed, forced_candidates=[], milliseconds=row["compute_ms"]))
            index += 1


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        try:
            serve(pipe)
        except EOFError:
            pass
        except Exception:
            pipe.send(dict(status="FAILED", error=traceback.format_exc()))
            raise
