"""Deterministic CPU-only test of AlpaSim MTGS same-timestamp cache semantics."""
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'envs/renderer_packages'))
base = ROOT / 'repos/alpasim-e2e-inspection/plugins/mtgs'
for name, folder in [('alpasim_mtgs',base/'src'),('alpasim_mtgs.server',base/'server')]:
    module=types.ModuleType(name);module.__path__=[str(folder)];sys.modules[name]=module
from alpasim_mtgs.server.engine.mtgs import MTGS

assert not torch.cuda.is_initialized()
renderer=MTGS.__new__(MTGS)  # Deliberately no constructor, asset loading or GPU operations.
renderer._world_cache_key=(1000,frozenset({'ego','car'}))
sentinel=object()
renderer.collected_gaussians={'means':sentinel}
a={'ego':np.zeros(6),'car':np.zeros(6)}
b={'ego':np.zeros(6),'car':np.array([2.,0.,0.,0.,0.,0.])}
assert set(a)==set(b) and not np.array_equal(a['car'],b['car'])
renderer.update_world(1000,b)
assert renderer.collected_gaussians['means'] is sentinel
assert not torch.cuda.is_initialized()
result={'status':'passed_CPU_cache_branch_test','same_timestamp':1000,'same_actor_ids':True,
        'changed_actor_x_m':2,'cache_returns_before_recompute':True,'cuda_initialized':False,
        'scope':'Direct CPU test of update_world early-return branch only; does not establish end-to-end pixel equivalence or renderer quality. Cache guard uses timestamp and actor IDs, not their poses.'}
out=ROOT/'operations/alpasim_mtgs_pose_cache_20261126';out.mkdir(parents=True,exist_ok=True)
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
