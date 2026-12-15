"""Queue-owned 16-card preflight for the four B23 instances."""
import datetime as dt
import json
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads((ROOT / "resources/NODE_PREFLIGHT_V2.json").read_text())["rows"]
    wanted = {row["node"] for row in rows}
    node = socket.gethostname()
    if node not in wanted:
        raise RuntimeError(f"B23 preflight received unexpected node {node}")
    torch.set_num_threads(1)
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count() == 16 and int(os.environ["WORLD_SIZE"]) == 16
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=dt.timedelta(seconds=90))
    value = torch.arange(64, device="cuda").float().reshape(8, 8)
    assert float((value @ value.T).sum().item()) == 510720
    rank_sum = torch.tensor(float(rank), device="cuda")
    dist.all_reduce(rank_sum)
    assert rank_sum.item() == 120.0
    assert torch.cuda.get_device_name(rank) == "PPU-ZW810E"
    assert Path("/mnt/data/navsim").is_dir()
    assert Path("/mnt/yehr_workspace/DrivoR").is_dir()
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        out = ROOT / "engineering/nodes"
        out.mkdir(parents=True, exist_ok=True)
        path = out / (node + ".json")
        with path.open("x") as f:
            json.dump({"status": "PASS_B23_NODE_REAL16", "node": node,
                       "time": dt.datetime.now(dt.timezone.utc).isoformat(),
                       "task": os.environ.get("COMPUTE_POOL_TASK"),
                       "devices": 16, "rank_sum": 120, "matrix_sum_each": 510720}, f)
        # Keep the first node's allocation until each of the four probes has
        # reached a different requested node.
        deadline = time.monotonic() + 165
        while not all((out / (name + ".json")).is_file() for name in wanted):
            if time.monotonic() >= deadline:
                raise TimeoutError("A requested B23 node did not reach the probe barrier")
            time.sleep(3)


if __name__ == "__main__":
    main()
