"""Independently reconcile the sealed full-test policy, outputs, official scores and physical hardware gate."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from checkpoint import TASK,checked,digest,read,save,verify,now
S=[20261121,20261122,20261123]
ANCHOR='v008-original-residual'

def main(name):
    verify(name);policy=checked(name);sig=digest(policy/'CHECKPOINT.json')
    p=TASK/'records'/name/'fulltest';f=read(p/'FREEZE.json');m=read(p/'inputs/MANIFEST.json');comp=read(p/'comparison.json')
    gate=read(p/'direct16.json');cfg=read(policy/'policy/config.json')
    assert f['archive']==sig==comp['archive_sha256']==gate['archive']
    assert f['version']==name and comp['selection_sha256']==digest(p/'FREEZE.json')
    assert f['seeds']==S==gate['seeds'] and cfg['num_trajectory_samples']==1
    assert m['split']=='TEST' and m['endpoints']==m['observations']==12146 and m['sessions']==44
    assert gate['status']=='accepted' and gate['cases']==32 and len(set(gate['devices']))==16 and gate['max_xy_m']<=.02 and gate['max_yaw_rad']<=.002
    assert len({x['log_name'] for x in read(p/'direct32.json')})==32 and gate['manifest']==digest(p/'direct32.json')
    from select_v008 import population
    collections,counts=population()
    split=read(policy/'training/split.json')
    roles=[set(split[k]['sessions']) for k in ('train','validation','confirm')]
    assert set.union(*roles)==collections['train'] and sum(len(x) for x in roles)==len(collections['train'])
    devs=[set(read(TASK/'records/round2-cohorts'/st/'MANIFEST.json')['collection_ids']) for st in ('dev2048','confirm3072')]
    assert not devs[0].intersection(devs[1]) and set.union(*devs)==collections['tune']
    assert not collections['test'].intersection(collections['train']|collections['tune'])
    cases={}
    for part,sha in m['parts'].items():
        path=p/'inputs'/part;assert digest(path)==sha
        for c in read(path):
            assert c['endpoint'] and c['token'] not in cases
            cases[c['token']]=(Path(part).stem,c['log_name'])
    assert len(cases)==12146 and len({x[1] for x in cases.values()})==136
    recorded=TASK/'work/fulltest'/name
    def validate_row(item):
        token,(part,log)=item
        z=read(recorded/part/'predictions'/(token+'.json'))
        assert z['archive']==sig and z['token']==token and z['model']=='edge-single' and z['seeds']==S and z['candidate_count']==1
        a=np.asarray(z['plans']);assert a.shape==(3,8,3) and np.isfinite(a).all()
    with ThreadPoolExecutor(8) as ex:list(ex.map(validate_row,cases.items()))
    summary={}
    for v in (1,2):
        info=read(p/f'v{v}.json');assert info['status']=='accepted' and info['sha256']==sig and info['seeds']==S
        path=p/f'v{v}-paired.csv';assert comp['metrics'][str(v)]['source_sha256']==digest(path)
        d=pd.read_csv(path,dtype={'token':str});a=pd.read_csv(TASK/'records'/ANCHOR/'fulltest'/path.name,dtype={'token':str})
        u=d.merge(a,on=['token','seed','log'],suffixes=('_policy','_anchor'),validate='one_to_one')
        assert set(u.token)==set(cases) and len(u)==len(a)==len(d)==12146*3
        assert (u.groupby('seed').token.nunique()==12146).all() and sorted(u.seed.unique())==S
        assert np.allclose(u.old_anchor,u.old_policy,rtol=0,atol=1e-12)
        assert all(cases[t][1]==l for t,l in zip(u.token,u.log,strict=True))
        means=(u.groupby('seed').new_policy.mean()*100)
        assert abs(float(means.mean())-info['score'])<1e-8
        delta=(u.new_policy-u.new_anchor)*100
        by=delta.groupby(u.log.str.rsplit('_',n=2).str[0]).agg(['sum','count'])
        idx=np.random.default_rng(26).integers(0,len(by),(10000,len(by)))
        ci=by['sum'].to_numpy()[idx].sum(1)/by['count'].to_numpy()[idx].sum(1)
        summary[str(v)]=dict(score=float(means.mean()),per_seed=means.to_dict(),vs_v008=float(delta.mean()),ci_vs_v008=np.quantile(ci,[.025,.975]).tolist(),
                             score_sha=digest(path),scenes=12146,seeds=S,session_count=len(by))
    assert len(list(recorded.glob('part-*/predictions/*.json')))==12146
    rc=dict(status='accepted',utc=now(),version=name,archive=sig,selection_hash=digest(p/'FREEZE.json'),full_manifest=digest(p/'inputs/MANIFEST.json'),
         partition_sessions={k:len(v) for k,v in collections.items()},selection_cohorts=[len(v) for v in devs],endpoints=12146,submitted_per_metric=36438,seeds=S,candidate_count=1,physical=gate,metrics=summary,both_above_85=all(x['score']>85 for x in summary.values()))
    assert rc['both_above_85']==comp['both_scores_above_85']
    save(p/'ACCEPTED.json',rc)
    print(name,{v:round(x['score'],3) for v,x in summary.items()},'both_above_85',rc['both_above_85'])
if __name__=='__main__':main(sys.argv[1])
