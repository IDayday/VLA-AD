"""Fail closed on incomplete/invalid official NAVSIM two-stage score CSV."""
import argparse
import json
from pathlib import Path
import math
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--csv',type=Path,required=True)
p.add_argument('--observations',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
source=json.loads(a.observations.read_text());assert source['status']=='passed'
tokens=[x['token'] for x in source['records']]
assert len(tokens)==5912 and len(set(tokens))==5912
df=pd.read_csv(a.csv)
assert 'token' in df and 'valid' in df and 'score' in df
summary_names=['extended_pdm_score_stage_one','extended_pdm_score_stage_two','extended_pdm_score_combined']
data=df[df.token.isin(tokens)]
assert len(data)==len(tokens) and data.token.is_unique and set(data.token)==set(tokens)
valid=data.valid.map(lambda x: str(x).lower()=='true')
assert valid.all(),f'{int((~valid).sum())} invalid scene scores'
scene_scores=pd.to_numeric(data['score'],errors='coerce')
assert scene_scores.map(lambda x: math.isfinite(x) and 0<=x<=1).all(), 'nonfinite or out-of-range scene score'
summary={}
for name in summary_names:
    row=df[df.token==name];assert len(row)==1
    assert str(row.iloc[0]['valid']).lower()=='true'
    score=float(row.iloc[0]['score']);assert math.isfinite(score) and 0<=score<=1
    summary[name]=score
assert len(df)==5915, f'unexpected total CSV rows {len(df)}'
out={'status':'passed','source_csv':str(a.csv.resolve()),'expected_and_valid_scene_count':len(tokens),
     'all_scene_scores_finite_and_in_unit_interval':True,
     'combined_score':summary['extended_pdm_score_combined'],'official_summary':summary,
     'unit':'0-1 EPDMS','used_for_baseline_selection':True,'used_for_training':False,
     'limitation':'Only verifies result coverage/validity; verify model variant and devkit independently.'}
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
