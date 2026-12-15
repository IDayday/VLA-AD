"""Verify unique local ranks and the exact 16-card collective on an adopted node."""

import os

import torch
import torch.distributed as dist


rank = int(os.environ["LOCAL_RANK"])
if torch.cuda.device_count() != 16 or int(os.environ["WORLD_SIZE"]) != 16:
    raise RuntimeError("Expected 16 visible devices and 16 local ranks")
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
try:
    values = torch.arange(1, 9, device=f"cuda:{rank}", dtype=torch.float32) * (rank + 1)
    expected = torch.arange(1, 9, device=f"cuda:{rank}", dtype=torch.float32) * 136
    dist.all_reduce(values)
    if not torch.equal(values, expected):
        raise RuntimeError(f"Incorrect 16-card all-reduce at rank {rank}")
finally:
    dist.destroy_process_group()
