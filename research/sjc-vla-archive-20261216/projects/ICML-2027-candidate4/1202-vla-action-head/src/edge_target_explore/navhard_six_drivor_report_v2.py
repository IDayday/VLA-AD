"""Keep committee and single-generator arms distinct across the existing native receipts."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ab_cpu_exact_replay import COMPLETE as EXACT_AB
from anchor_explore import OLD, TASK, digest, read, unchanged, validated_score
from bc_expand import bind
from navhard_a_search import COMPARATOR, LEADER
from navhard_six_drivor import LOCK, ROOT, SELECT
from recording_selection import per_scene


KEYS={'TEST':'v1','NAVHARD':'navhard'}
REPAIR=ROOT/'same-label-committee-recovery.json'


def prepare():
    sub={}
    for split,which in KEYS.items():
        folder=ROOT/split
        fixed=folder/(LEADER+'.json')
        existing=folder/which/'complete.json'
        raw=read(folder/'exports.json')
        native=read(existing)
        center=read(SELECT)['target_arms']
        if (set(center)!=set(raw['aliases']) or LEADER not in center or LEADER in native['models']
                or set(native['models'])!=set(center)-{LEADER} or raw['unique'][LEADER]!=bind(fixed)):
            raise ValueError('Only the real already-exported sixth committee variant needs native scoring')
        original=read(EXACT_AB)['roles']['A']['prediction'] if split=='TEST' else {
            'path':str((COMPARATOR/(LEADER+'.json')).relative_to(TASK)),
            'sha256':read(COMPARATOR/'accepted.json')['forecast_sha256']}
        if original==bind(fixed) or original['sha256']==bind(fixed)['sha256']:
            raise ValueError('The first and sixth proposal committees actually share the same track')
        sub[split]={'existing_five':bind(existing),'frozen_sixth':bind(fixed),'current_A_separate':original}
    unchanged(REPAIR,{'cases':sub,'source_choice':bind(SELECT),'prior_study':bind(LOCK),
                     'alias_collision_resolved':True,'no_parameters_or_commands_changed':True})
    return read(REPAIR)


def score(split):
    repaired=prepare()
    sha=repaired['cases'][split]['frozen_sixth']
    file=TASK/sha['path']
    protocol=KEYS[split]
    folder=ROOT/split
    accepted=folder/f'{protocol}-sixth'
    if not accepted.exists():
        with TemporaryDirectory(dir=folder) as temp:
            other=Path(temp)/protocol
            subprocess.run([sys.executable,'-Bu','src/score_policies.py','--split',split,'--protocol',protocol,
                            '--workers','16','--verify-scenes','16','--output',str(other),
                            '--predictions',f'{LEADER}={file}'],cwd=TASK,check=True)
            other.rename(accepted)
    if read(accepted/'complete.json')['predictions'][LEADER]['sha256']!=sha['sha256']:
        raise ValueError('An incorrect committee variant was scored')


def report():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows

    repaired=prepare()
    population=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),population,population)
    base=COMPARATOR/'native/complete.json'
    prior_native=read(base)
    prior_v1=read(EXACT_AB)['roles']['A']['official']['v1']['cpu_exact']
    previous=100*official_rows(base.parent,prior_native,LEADER,set(population),mapping)
    metadata=pd.read_csv(base.parent/LEADER/'per-scene.csv.gz',dtype={'token':str},usecols=['token','log_name']).set_index('token').log_name
    rec,membership,sizes=np.unique([metadata.loc[a].rsplit('_',2)[0] for a,_ in mapping],return_inverse=True,return_counts=True)
    rng=np.random.default_rng(271507)
    sample=rng.multinomial(len(rec),np.full(len(rec),1/len(rec)),size=10000)
    exact_a=read(EXACT_AB)['roles']['A']['official']['v2']['cpu_exact']['native_receipt']
    v2=TASK/exact_a
    cohort=per_scene(v2.parent,read(v2),LEADER).log_name
    if len(rec)!=34 or cohort.str.rsplit('_',n=2).str[0].nunique()!=44:
        raise ValueError('Changed recording coverage')
    saved={}
    for name in read(SELECT)['target_arms']:
        which=('-sixth' if name==LEADER else '')
        v1=ROOT/'TEST'/f'v1{which}'/'complete.json'
        hard=ROOT/'NAVHARD'/f'navhard{which}'/'complete.json'
        document=read(hard)
        if (document['scenes'],document['groups'],document['hard_mapping_sha256'],document['binding_sha256'])!=(
            5912,225,digest(HARD_MAPPING),digest(BINDING)) or not document['full_split_covered']:
            raise ValueError('Fresh results did not use the same official physical responses')
        forecasts={split:bind(ROOT/split/(name+'.json')) for split in KEYS}
        observed=validated_score(v1,name,forecasts['TEST']['sha256'],'v1')
        if not per_scene(v1.parent,read(v1),name).index.equals(cohort.index) or document['predictions'][name]['sha256']!=forecasts['NAVHARD']['sha256']:
            raise ValueError('Official candidate requests or predictions were not the declared ones')
        values=100*official_rows(hard.parent,document,name,set(population),mapping)
        differences=values-previous
        rows=np.stack([np.bincount(membership,weights=v) for v in differences.T],axis=1)
        conf=np.quantile((sample@rows)/(sample@sizes)[:,None],(.025,.975),axis=0).T
        score={k:document['models'][name][k] for k in METRICS}
        if not np.allclose(values.mean(0),list(score.values()),atol=1e-8,rtol=0):
            raise ValueError('Wrong official ensemble aggregator')
        saved[name]={'v1':observed,'navhard':{'native':bind(hard),'prediction':forecasts['NAVHARD'],'scores':score,
                    'delta_from_current_A':{k:{'value':float(a),'ci95':b.tolist()}
                     for k,a,b in zip(METRICS,differences.mean(0),conf,strict=True)}},
                     'passes_both':observed['value']>=94 and score['value']>=45}
    keeps=[k for k,r in saved.items() if r['passes_both']]
    choice=max(keeps,key=lambda k:saved[k]['navhard']['scores']['value']) if keeps else None
    unchanged(ROOT/'accepted.json',{'candidates':saved,'current_A':{'navhard':bind(base),'v1':prior_v1},'selected_for_A':choice,
             'selection_uses_full_target':True,'NAVTEST_rows':12146,'NAVTEST_recordings':44,
             'NavHard_groups':225,'NavHard_scenes':5912,'NavHard_recordings':34,'frozen':bind(LOCK),
             'source_choice':bind(SELECT),'supplemental_committee_repair':bind(REPAIR)})
    print({k:(v['v1']['value'],v['navhard']['scores']) for k,v in saved.items()},choice,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','score','report'))
    p.add_argument('--split',choices=KEYS)
    a=p.parse_args()
    if a.phase=='score':score(a.split)
    else:{'prepare':prepare,'report':report}[a.phase]()
