"""Compare the identical sample commands produced by the original and candidate head actors."""
import json

import numpy as np
import torch

from device_actor import DeviceActor
from selected_actor import Actor, HOME, ORIGINAL, FIXED, CANDIDATES, REFERENCES, selection


torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
with np.load(ORIGINAL/'delivery/edge-g2-94-92/example-features.npz') as sample:
    inputs=[torch.from_numpy(sample[name][:8]) for name in ('z','query','aux')]
    tokens=sample['tokens'][:8].astype(str)
conf={'base':{'seeds':[*FIXED,*CANDIDATES],'reference':list(REFERENCES)},**selection()}
exact=Actor(conf)
original=json.load((ORIGINAL/'runtime/edge-target-explore/human-same-anchor-ab/initial/TEST/e10-a00.json').open())
raw=[tuple(x[j:j+1] for x in inputs) for j in range(len(tokens))]
ref=[exact.bank(*row,'AB') for row in raw]
np.testing.assert_array_equal(np.concatenate([v[:,0] for v in ref]),np.array([original[k] for k in tokens],np.float32))
proof={'cases':len(tokens),'original_full_A_bitwise':True,'device':'cpu','gpu_tolerance':.005}
try:
    gpu=DeviceActor(conf,'cuda:0')
    actual=[gpu.bank(*row,'AB') for row in raw]
    error=float(np.max(np.abs(np.asarray(actual)-np.asarray(ref))))
    if np.isfinite(error): proof['gpu_max_abs_vs_exact_cpu']=error
    if np.isfinite(error) and error <= .005: proof['device']='cuda'
except (RuntimeError,ValueError) as exc:
    proof['gpu_verification_error']=type(exc).__name__+': '+str(exc)[:170]
(HOME/'records/numeric-smoke.json').write_text(json.dumps(proof,allow_nan=False)+'\n')
print(proof,flush=True)
