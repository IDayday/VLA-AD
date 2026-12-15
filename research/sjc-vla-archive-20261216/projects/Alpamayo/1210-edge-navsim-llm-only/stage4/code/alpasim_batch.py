"""Apply the historical Batch 4 simulator to the selected frozen checkpoint."""

import argparse
import asyncio
import importlib.util
import json
import logging
import os
from pathlib import Path
import signal
import socket
import sys


HERE = Path(__file__).resolve().parent
B4_ALPASIM = Path(os.environ["BATCH4"]) / "selection/alpasim"
sys.path.insert(0, str(B4_ALPASIM))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port-base", type=int, default=27300)
    parser.add_argument("--rollout-timeout", type=int, default=2700)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())

    spec = importlib.util.spec_from_file_location("batch4_alpasim_batch", B4_ALPASIM / "batch.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    baseline = batch.baseline
    if args.verify:
        from campaign import use_common_torch
        import verify

        use_common_torch()
        asyncio.run(verify.verify(args.output, smoke=plan.get("smoke_steps") is not None))
        return 0
    if os.getenv("COMPUTE_POOL_TASK"):
        node = socket.gethostname()
        if node != os.environ["COMPUTE_POOL_NODE"] or node.removesuffix("-master-0") not in plan["eligible_jobs"]:
            raise RuntimeError(f"Unauthorized AlpaSim node: {node}")

    def prepare_worker(plan, cases, out, base_port):
        user, network, _ = batch.prepare_worker(plan, cases, out, base_port)
        return user, network, ["/bin/bash", HERE / "alpasim_driver.sh", out / "driver-config.yaml"]

    baseline.ensure_cpu_libraries()
    signal.signal(signal.SIGTERM, baseline.request_stop)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    baseline.prepare_worker = prepare_worker
    baseline.__file__ = str(Path(__file__).resolve())
    return baseline.supervise(args, plan) if args.rank is None else baseline.worker(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
