import kernel as k
import tracking19, broadphase
from core import batch, load_cache
import json, os

d = k.R / "noisemap19"
r = json.loads((d / "random.json").read_bytes())[0]
print(k.c.WEIGHT, k.c.CACHE, k.c.metric(r), len(os.sched_getaffinity(0)))
print(batch([r], "cpu")[0].shape, load_cache(r).ego_state)
print(k.c.make_model([]).ddim_t)
