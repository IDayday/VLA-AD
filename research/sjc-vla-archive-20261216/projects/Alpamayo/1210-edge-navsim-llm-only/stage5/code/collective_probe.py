"""Measure the 48-rank FP32 collective workload with the actual PCCL runtime."""

from datetime import timedelta
import os
from pathlib import Path
from time import perf_counter
import sys

import torch
import torch.distributed as dist

from screen import write


def main(output):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(seconds=80))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 48:
            raise ValueError(f"Expected 48 ranks, got {world}")
        device = torch.device("cuda", local)
        check = torch.tensor(rank, dtype=torch.int32, device=device)
        dist.all_reduce(check)
        if check.item() != world * (world - 1) // 2:
            raise RuntimeError("PCCL correctness reduction failed")
        data = torch.zeros(25 * 1024**2 // 4, dtype=torch.float32, device=device)
        for _ in range(12):
            dist.all_reduce(data)
        torch.cuda.synchronize()
        runs = []
        for _ in range(3):
            dist.barrier()
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(330):
                dist.all_reduce(data)
            torch.cuda.synchronize()
            elapsed = torch.tensor(perf_counter() - start, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            runs.append(float(elapsed))
        if rank == 0:
            write(output, dict(status="PASS", world_size=world, tensor_dtype="float32",
                               bucket_bytes=data.numel() * 4, buckets=330, max_rank_seconds=runs))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
