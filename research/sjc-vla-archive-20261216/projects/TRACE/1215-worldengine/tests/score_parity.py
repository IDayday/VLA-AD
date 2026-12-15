"""Compare the first release package with the actual Alpamayo scoring entry point."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from importlib import import_module
v=int(sys.argv[1])
root=Path('/mnt/workspace/Alpamayo/1121-first-baselines/code/navsim_r2')
sys.path.insert(0,str(root))
from score import runtime,scoring,score_case
runtime(v)
ctx=scoring(v)
from aggregate import reduce_seed,V1_FIELDS,V2_FIELDS
reference=[]
for r,t in zip(json.loads(Path('tests/sample.json').read_text()),json.loads(Path('tests/raw.json').read_text()),strict=True):
    pred=dict(token=t['token'],seeds=[20261122],plans=[t['poses']],candidate_count=1,model='constant-speed')
    reference.extend(score_case(v,r,pred,ctx))
final,summary=reduce_seed(pd.DataFrame(reference),v,None)
orig=json.loads(Path(f'work/eval-only/v{v}.json').read_text())
candidate=pd.DataFrame(orig['rows']).set_index('token')
ref=final.set_index('token')
fields=list(V1_FIELDS if v==1 else V2_FIELDS)+['score']
assert sorted(candidate.index)==sorted(ref.index)
cols=candidate.loc[ref.index,fields].astype(float)
base=ref[fields].astype(float)
np.testing.assert_allclose(cols,base,atol=1e-7,rtol=0,equal_nan=True)
out=dict(version=v,source=str(root),token=list(ref.index),metrics=fields,diff=(cols-base).abs().max().to_dict(),score_100=summary['value'],seed=20261122,ec_pairs=len(orig['adjacent']))
Path(f'receipts/parity-v{v}.json').write_text(json.dumps(out,indent=1))
print(out)
