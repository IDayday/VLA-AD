"""Measure both role settings in the same one-thread action-head implementation."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np
import torch

TASK=Path(__file__).resolve().parents[2]
PACKAGE=TASK/'delivery/edge-g2-ab-human'
sys.path.insert(0,str(PACKAGE))
from run_shared import SharedForward, load_config

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assets,rules=load_config()
    model=SharedForward(assets)
    heads=list(model.ensemble.generators.values())
    references=model.ensemble.original.references
    assert len(heads)==6 and len(references)==3
    params=lambda m:sum(p.numel() for p in m.parameters())
    counts={'six_proposers_and_their_scores':[params(m) for m in heads],'three_human_reference_heads':[params(m) for m in references]}
    fixture=TASK/'delivery/edge-g2-94-92/example-features.npz'
    with np.load(fixture,allow_pickle=False) as a:
        obs=[(a['z'][i:i+1].copy(),a['query'][i:i+1].copy(),a['aux'][i:i+1].copy()) for i in range(8)]
    sums={}
    for role,r in rules.items():
        numerical=[model.for_readouts(*x,(r,))[0].numpy() for x in obs]
        sums[role]=hashlib.sha256(np.concatenate(numerical).tobytes()).hexdigest()
    ts={k:[] for k in rules}
    for rep in range(10):
        for i,x in enumerate(obs):
            sequence=('A','B') if (i+rep)%2==0 else ('B','A')
            for role in sequence:
                start=perf_counter_ns();model.for_readouts(*x,(rules[role],))
                ts[role].append((perf_counter_ns()-start)/1e6)
    result={'scope':'action heads only on DSW CPU; one PyTorch intraop and interop thread; batch one; cached causal VLM observation',
            'parameters':counts,'total_action_head_parameters':sum(map(sum,counts.values())),
            'fixture':{'file':str(fixture.relative_to(TASK)),'sha256':digest(fixture),'real_observations':8},
            'warmup_per_role':8,'measured_per_role':80,'both_use_same_parameters':True,
            'readouts':{k:r.native() for k,r in rules.items()},'output_hash_on_fixture':sums,
            'median_ms':{k:float(np.median(v)) for k,v in ts.items()},'p90_ms':{k:float(np.quantile(v,.9)) for k,v in ts.items()},
            'measurements_ms':ts,'implementation_sha256':digest(PACKAGE/'run_shared.py')}
    out=TASK/'results/evening-scorecard/closed-deployment/human-single-thread-cost.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(counts,result['total_action_head_parameters'],result['median_ms'],result['p90_ms'])
if __name__=='__main__':main()

