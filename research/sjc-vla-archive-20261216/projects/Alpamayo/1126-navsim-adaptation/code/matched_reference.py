"""Compare the same 96 main tokens with accepted ReCogDrive base scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cohorts import TASK
recog=TASK.parents[1]/'ReCogDrive'
v2=recog/'1102-navsim_v2_epdms_evaluation'
w=TASK/'work'
tokens=[c['token'] for c in json.loads((w/'holdout.json').read_text()) if c['endpoint']]
bind=json.loads((v2/'resources/DATA.json').read_text())
index={c['token']:c['global_index'] for c in bind['rows'] if c['token'] in tokens}
assert len(index)==len(tokens)==96
p=recog/'1102-repair_framework_consolidation_batch13/stage8_multi_experts/RL_v1/run_v1/workflow/scorers/MULTI_RL_v1_K32_L15_S20261026/formal/epoch4/evaluation/TEST/RESULTS.npz'
z=np.load(p,allow_pickle=False)
assert np.array_equal(z['indices'],np.sort(bind['indices']['TEST']))
rl_v1=pd.Series(z['base_PDMS'],index=z['indices']).loc[[index[t] for t in tokens]].mean()
rows=[]
for t in tokens:
    for seed in range(5):
        p=recog/'1010-il_baseline/results/official_il/navtest'/f'S{seed}'/'records'/(t+'.json')
        r=json.loads(p.read_text());assert r['token']==t and r['seed_index']==seed and r['valid'];rows.append(r['score']['score'])
refs={'v1':{'ReCogDrive RL':rl_v1,'ReCogDrive IL':float(np.mean(rows)*100)},'v2':{}}
for m,root,pattern in [('ReCogDrive RL',v2/'summary/TEST','BASE_S*.csv'),('ReCogDrive IL',v2/'il_baseline/summary/TEST','IL_BASE_S*.csv')]:
    frames=[pd.read_csv(p,dtype={'token':str}).set_index('token').loc[tokens] for p in root.glob(pattern)]
    assert len(frames)==5
    for f in frames:assert f['index'].to_list()==[index[t] for t in tokens]
    refs['v2'][m]=float(pd.concat(frames).score.mean()*100)
for v in (1,2):
    data=json.loads((w/f'frequency/holdout/1.5/dense-v{v}.json').read_text())
    refs['v'+str(v)]['Alpamayo 1.5 original']=data['old']
    refs['v'+str(v)]['Alpamayo 1.5 dense']=data['new']
    refs['v'+str(v)]['fraction_of_RL_gap_closed']=data['delta']/(refs['v'+str(v)]['ReCogDrive RL']-data['old'])
(w/'matched-reference.json').write_text(json.dumps(refs,indent=2))
