"""Independent prospective projection panel on the frozen HUGSIM reconstruction selection."""
import argparse
import importlib.util
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location("factorial_runner", HERE.parent / "run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from project import submitted

ARMS = ("low","high","rlsmooth","mid")
METHOD = HERE.parents[1] / "projection/method.py"


def validate(attempt, result, case):
    import json
    trace = attempt / "factor-plans.jsonl"
    frames = [json.loads(line) for line in trace.read_text().splitlines()]
    for i, r in enumerate(frames):
        if (r["step"], r["seed"], r["arm"]) != (i, case["seed"]+i, case["arm"]):
            raise ValueError("Projection trace identity differs")
        np.testing.assert_array_equal(submitted(r["il"],r["rl"],r["twist"],r["arm"]),r["submitted"])
    if not frames or result["frames"]!=len(frames) or result["official_metrics_sha256"]!=base.sha256(attempt/"OFFICIAL_METRICS.json"):
        raise ValueError("Projection score/decision receipts do not agree")
    return dict(rows=len(frames), first_input_sha256=frames[0]["input_sha256"],
                first_noise_sha256=frames[0]["noise_sha256"], first_reasoning_sha256=frames[0]["reasoning_sha256"],
                mean_actor_ms=float(np.mean([r["compute_ms"] for r in frames])),trace_sha256=base.sha256(trace))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--scenario", action="append")
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--manifest-only", action="store_true")
    args = p.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        p.error("Use a single output directory name")
    out = base.LOGS / args.run
    out.mkdir(parents=True,exist_ok=True)
    if args.rank is not None:
        # Use the original rendering, controller, work claiming and scorer with this panel's actor.
        base.HERE = HERE
        base.validate = validate
        base.rank_run(out,args.rank,args.world)
        return
    cases = base.select(args.scenario,args.arms,args.seed,False)
    with base.exclusive(out/".driver.lock"):
        frozen = out/"frozen-code"
        frozen.mkdir(exist_ok=True)
        method = frozen/"method.py"
        if not method.exists():
            shutil.copy2(METHOD,method)
        meta = base.protocol(cases)
        meta.update(intervention_grid="Endpoint-preserving controls on 8 poses at 2 Hz, 4 seconds",
                    twist="Measured current body vx and vy, yaw-rate from last two causal 0.1s interpolated headings",
                    constraints="Model from frozen-code/method.py; no outcome, scene label or source rollout is an input")
        for path in (HERE/"project.py",HERE/"run.py",HERE/"run.sh",HERE/"actor.py",METHOD):
            meta["hashes"][str(path)] = base.sha256(method if path==METHOD else path)
        path = out/"protocol.json"
        if path.exists() and base.read(path)!=meta:
            raise ValueError("Pre-registered projection protocol differs")
        base.write(path,meta)
        if args.manifest_only:
            return
        devices = os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")
        if not all(devices) or len(set(devices))!=len(devices):
            raise ValueError("Invalid accelerator allocation")
        devices = devices[:len(cases)]
        workers=[]
        try:
            for rank,device in enumerate(devices):
                env = {**os.environ,"CUDA_VISIBLE_DEVICES":device,"HUG_PROJECTION_FROZEN":str(frozen)}
                with (out/f"worker-{rank:02}.log").open("a") as log:
                    workers.append(subprocess.Popen([sys.executable,"-B",__file__,args.run,"--rank",str(rank),"--world",str(len(devices))],
                                                    env=env,stdout=log,stderr=subprocess.STDOUT))
            failed = [i for i,w in enumerate(workers) if w.wait()]
            if failed:
                raise RuntimeError(f"Failed projection ranks {failed}")
        finally:
            for w in workers:
                if w.poll() is None:
                    w.terminate()
            for w in workers:
                w.wait()
        receipts = [base.read(base.receipt_dir(out,c)/"accepted.json") for c in cases]
        if [r["case"] for r in receipts]!=cases:
            raise ValueError("Projection missing requested cases")
        base.write(out/"acceptance.json",dict(complete=True,episodes=len(receipts),protocol_sha256=base.sha256(path),receipts=receipts))
        print(f"Accepted {len(receipts)} projection episodes",flush=True)


if __name__ == "__main__":
    main()
