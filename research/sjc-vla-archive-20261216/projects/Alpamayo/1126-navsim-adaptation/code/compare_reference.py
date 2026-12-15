"""Compare direction-stratified v2 loss with both published ReCogDrive checkpoints."""
from pathlib import Path
import json
import pandas as pd
from cohorts import TASK,BASE
work=TASK/'work'
ref=TASK.parents[1]/'ReCogDrive/1102-navsim_v2_epdms_evaluation'
cases=pd.read_csv(work/'observations.csv',dtype={'token':str}).set_index('token')
rows=[]
for name,paths in [('ReCogDrive IL',sorted((ref/'il_baseline/summary/TEST').glob('IL_BASE_S*.csv'))),
                   ('ReCogDrive RL',sorted((ref/'summary/TEST').glob('BASE_S*.csv'))),
                   *[(m,sorted((BASE/'summary/v2'/m).glob('TEST-*.csv'))) for m in ['1.5','edge-single']]]:
    assert len(paths)==(3 if name in ['1.5','edge-single'] else 5)
    frames=[]
    for p in paths:
        f=pd.read_csv(p,dtype={'token':str}).set_index('token')
        assert set(f.index)==set(cases.index) and f.index.is_unique
        frames.append(f[['score','drivable_area_compliance','no_at_fault_collisions','ego_progress']])
    ave=pd.concat(frames).groupby(level=0).mean().join(cases[['cmd']])
    for cmd,g in ave.groupby('cmd'):
        d=g.drop(columns='cmd').mean().mul(100).to_dict()
        rows.append(dict(model=name,cmd=int(cmd),n=len(g),**d))
(work/'reference_by_command.json').write_text(json.dumps(rows,indent=2))
