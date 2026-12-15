"""Audit the two completed 66-case shards plus the fixed 16-case gate without imputing outcomes."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
import numpy as np

T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/'src/edge_external'))
from navsafe_expert_comparison import verify
from navsafe_runner import read

ROOT=T/'runtime/edge-external/navsafe'
A='human-six-e10-a00'
JOINT='proposal-ensemble-se2-mean'
GROUPS=('paired-gate-v1','balanced-shard-02-v1','balanced-shard-03-v1')
OUT=T/'results/evening-scorecard/closed-deployment'


def ref(path):
    with path.open('rb') as stream:
        return {'path':str(path.relative_to(T)),'sha256':file_digest(stream,'sha256').hexdigest()}


def main():
    now=ROOT/'human-final-a'; other=ROOT/'ensemble-final-b'
    full=other/'matched-full-with-single'
    accepted=read(full/'complete.json')
    assert accepted['scenes']==accepted['scored']==280 and ref(full/'paired-scenes.csv')['sha256']==accepted['csv']
    with (full/'paired-scenes.csv').open(newline='') as f:
        prior={r['case']:r for r in csv.DictReader(f)}
    own=verify(now,GROUPS,(A,));comp=verify(other,GROUPS,(JOINT,))
    assert set(own)==set(comp) and len(own)==148 and set(own)<set(prior)
    p=read(now/'freeze.json');q=read(other/'freeze.json')
    assert {k:v for k,v in p.items() if k!='frozen_weights'}=={k:v for k,v in q.items() if k!='frozen_weights'}
    ids=sorted(own);controls=['winner','native-soft-mix','expert','bc-mean-joint-a33',JOINT]
    paths=sorted([d/i/'accepted.json' for d in (now,other) for i in GROUPS])
    rows=[]
    for t in ids:
        left=own[t][A];right=comp[t][JOINT]
        assert left['observed']['first']==right['observed']['first'] and left['state']==right['state']=='SCORED'
        assert abs(float(prior[t][JOINT])-right['score'])<1e-10 and 0<=left['score']<=100
        rows.append({'token':t,'recording':prior[t]['source_recording'],'A':left['score'],
                     **{k:float(prior[t][k]) for k in controls},'native_metric_sha256':left['metric_sha256']})
    rec,idx,count=np.unique([r['recording'] for r in rows],return_inverse=True,return_counts=True)
    draws=np.random.default_rng(271788).multinomial(len(rec),np.full(len(rec),1/len(rec)),size=10000)
    vals=lambda k:np.array([r[k] for r in rows]);v=vals('A');effects={}
    for k in controls:
        baseline=vals(k);delta=v-baseline;boot=(draws@np.bincount(idx,weights=delta))/(draws@count)
        effects[k]={'control_DS':float(baseline.mean()),'A_minus_control':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
    out=OUT/'navsafe-v1-hard-148.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    data={'scope':'Fixed 16-case gate plus two fully completed 66-case groups; includes no partial episodes. A complete-population score still requires 132 other registered cases.',
          'actor':A,'complete_groups':list(GROUPS),'cases':len(rows),'source_recordings':len(rec),'full_target':280,
          'official_per_episode_DS_mean':float(v.mean()),'successes':sum(own[t][A]['success'] for t in ids),
          'control_pairs':effects,'mean_needed_on_other_132_for_full_DS_70':float((70*280-v.sum())/132),
          'all_initial_cameras_and_history_match':True,'rows':ref(out),'native_groups':[ref(p) for p in paths],
          'full_control_scores':ref(full/'complete.json')}
    (OUT/'navsafe-v1-hard-148.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(len(rows),len(rec),data['official_per_episode_DS_mean'],data['mean_needed_on_other_132_for_full_DS_70'])
if __name__=='__main__':main()
