import os, torch, time
import torch.distributed as dist

torch.set_num_threads(1)
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("gloo")
x = torch.ones(2**18, dtype=torch.float32, device="cuda") * rank
t = time.monotonic()
dist.broadcast(x, 0)
assert not x.max().item()
x.fill_(rank)
dist.all_reduce(x)
assert x.min() == 28 and x.max() == 28
dist.all_gather([torch.empty_like(x[:2]) for k in range(8)], x[:2])
if not rank:
    print("GLOO-PASS", time.monotonic() - t)
dist.destroy_process_group()
