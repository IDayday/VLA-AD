"""Qualify exact prompt reuse on a new node before using it for shared shards."""
from contextlib import contextmanager
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from unittest.mock import patch

import pipeline
from prepare import MAIN, WORK, read, write

HELPER = "dlc1w5979ncgqbmd"
SCRIPT = Path(__file__).resolve()


def reuse_runner():
    from infer_stable import Runner
    from prefill_reuse import reuse_lower_prompt

    class ReuseRunner(Runner):
        def scene(self, case):
            inputs = super().scene(case)
            self.prompt_width = inputs["input_ids"].shape[-1]
            return inputs

        @contextmanager
        def visit(self):
            with super().visit(), reuse_lower_prompt(self.model, self.prompt_width) as counts:
                self.reuse_counts = counts
                yield

    return ReuseRunner


def probe(rank, root):
    import torch
    from infer_stable import Runner

    cases = read(WORK/"cases.json")
    serial = read(WORK/"dsw/rank-0.json")["rows"]
    tokens = sorted({name.split("/")[0] for name in serial})
    token = tokens[rank % len(tokens)]
    case = cases[token]
    names = ["65-period-32-mean-1", "65-period-32-ot-1",
             "65-period-32-covariance-likelihood", "156-end-96-ot-likelihood"]
    runner = reuse_runner()()
    inputs = runner.scene(case)
    times = {}
    # Exclude the first candidate in each visit from timing. It fills the prompt cache.
    order = ("reuse", "native") if rank % 2 else ("native", "reuse")
    for mode in order:
        context = runner.visit() if mode == "reuse" else Runner.visit(runner)
        with context:
            elapsed = []
            for name in names:
                start = time.monotonic()
                row = runner.run(inputs, case, name, (MAIN,))
                torch.cuda.synchronize()
                elapsed.append(time.monotonic() - start)
                expected = {k: v for k, v in serial[f"{token}/{name}"].items() if k != "score"}
                assert row == expected, (rank, token, name, mode)
        times[mode] = elapsed[1:]
    assert runner.reuse_counts == {"captured": 1, "reused": len(names) - 1}
    write(root/f"rank-{rank:02d}.json", {"times": times, "token": token, "checked": len(names),
          "peak_allocated_bytes": torch.cuda.max_memory_allocated()})


def qualify(devices):
    node = os.environ["COMPUTE_POOL_NODE"]
    root = WORK/f"prefill-gate-{node}"
    receipt = root/"receipt.json"
    if receipt.exists():
        return read(receipt)["status"] == "accepted"
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    lanes = int(os.getenv("BATCH4_LANES", "4"))
    for rank, device in enumerate(devices * lanes):
        with (root/f"rank-{rank:02d}.log").open("w") as log:
            jobs.append(subprocess.Popen([sys.executable, "-B", str(SCRIPT), "probe", str(rank), str(root)],
                                        stdout=log, stderr=subprocess.STDOUT,
                                        env=os.environ | {"CUDA_VISIBLE_DEVICES": device}))
    try:
        failed = [rank for rank, job in enumerate(jobs) if job.wait() != 0]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
            job.wait()
    if failed:
        write(receipt, {"status": "native_fallback", "failed_ranks": failed})
        return False
    rows = [read(root/f"rank-{rank:02d}.json") for rank in range(len(jobs))]
    ratios = [sum(r["times"]["reuse"]) / sum(r["times"]["native"]) for r in rows]
    faster = median(ratios) <= .96
    write(receipt, {"status": "accepted" if faster else "native_fallback",
                    "exact_comparisons": 2*sum(r["checked"] for r in rows),
                    "devices": len(devices), "lanes_per_device": lanes,
                    "median_reuse_to_native_time": median(ratios),
                    "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows)})
    return faster


def main():
    mode, phase, *args = sys.argv[1:]
    if mode == "probe":
        probe(int(phase), Path(args[0]))
        return
    if mode == "gpu":
        import infer
        from infer_stable import Runner

        runner = reuse_runner() if os.getenv("BATCH4_REUSE_PREFILL") == "1" else Runner
        with patch.object(infer, "Runner", runner):
            pipeline.gpu_worker(phase, *map(int, args))
        return

    native_gate = pipeline.perform_gate

    def gated(devices, directory):
        native_gate(devices, directory)
        if (os.environ["COMPUTE_POOL_NODE"].split("-master-")[0] == HELPER
                and qualify(devices)):
            os.environ["BATCH4_REUSE_PREFILL"] = "1"

    # Keep the original scheduler and its verified checkpoint format.
    with patch.object(pipeline, "__file__", str(SCRIPT)), patch.object(pipeline, "perform_gate", gated):
        pipeline.launch(phase, mode)


if __name__ == "__main__":
    main()
