"""Verify original one-head commands and common-bank scoring on real observations."""
import numpy as np
import torch

from open_pipeline import write
from scorer_actor import HOME, ORIGINAL, REFERENCE, SCORERS, SharedScorers, candidates, config
from selected_actor import Actor


torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
with np.load(ORIGINAL/'delivery/edge-g2-94-92/example-features.npz') as sample:
    rows=[tuple(torch.from_numpy(sample[key][i:i+1]) for key in ('z','query','aux')) for i in range(8)]
diagonals={str(seed):{'seeds':[seed],'reference':REFERENCE} for seed in SCORERS}
same_seed={str(seed):config(seed,[seed]) for seed in SCORERS}
all_cases={**candidates(),**same_seed}
before=Actor(diagonals)
exact=SharedScorers(all_cases)
roles=('A','B')
cpu=np.stack([exact.bank(*row,roles) for row in rows])
aligned=cpu.reshape(len(rows),1,2,len(all_cases),8,3)[:,:,:,3:].reshape(len(rows),1,6,8,3)
np.testing.assert_array_equal(aligned,np.stack([before.bank(*row,roles) for row in rows]))

with torch.inference_mode():
    obs=exact.observe(*rows[0])
    geometry,features,own=exact.generate(SCORERS[0],obs)
    assert geometry.shape==(1,64,8,3)
    assert len({tuple(exact.values[seed](features).flatten().tolist()) for seed in SCORERS})==3
    torch.testing.assert_close(own,exact.values[SCORERS[0]](features),rtol=0,atol=0)

gpu=SharedScorers(all_cases,'cuda:0')
actual=np.stack([gpu.bank(*row,roles) for row in rows])
error=float(np.max(np.abs(actual-cpu)))
if not np.isfinite(error) or error>.005:
    raise ValueError(f'PPU and CPU commands differ by {error}, above the previous 0.005 tolerance')
receipt={'cases':len(rows),'same_seed_original_bitwise':True,'shared_scorer_input':True,
         'gpu_max_abs_vs_exact_cpu':error,'gpu_tolerance':.005,'device':'cuda'}
write(HOME/'records/numeric-smoke.json',receipt)
print(receipt,flush=True)
