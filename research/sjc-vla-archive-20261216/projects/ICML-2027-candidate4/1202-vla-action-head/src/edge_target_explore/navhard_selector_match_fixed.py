"""Pair the one exploratory selector against the two predeclared fixed commands."""

from pathlib import Path

import numpy as np
import pandas as pd

from anchor_explore import OLD,TASK,read,digest,unchanged
from bc_expand import bind
from navhard_selector_target import directory
from recording_selection import per_scene


ROOT=directory('exploratory-vision-hard')
EN=OLD/'navhard-six-drivor/top-v1-fallback/frozen.json'
HARD=OLD/'six-hard-closure/NAVTEST/accepted.json'
CONTROLS=OLD/'navhard-b-control-decomposition/accepted.json'
NAMES=('vision-hard','v1-e25-a17','six-hard-mean')


def checked(item):
    path=TASK/item['path']
    if bind(path)!=item:raise ValueError('Changed official evaluation source')
    return path


def summarize():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows

    actual=read(ROOT/'accepted.json')
    fixed=read(EN)
    hard=read(HARD)['both_true_protocols']['v1']['hard']
    reactive=read(CONTROLS)['immutable_B_and_controls']['six-hard-mean']
    chosen=actual['candidates']['vision-hard']
    nav1={k:v for k,v in zip(NAMES,(chosen['v1'],fixed['native_v1'],hard),strict=True)}
    records={}
    arrays={}
    for name,summary in nav1.items():
        doc=checked({'path':summary['native_receipt'],'sha256':summary['native_receipt_sha256']})
        r=read(doc)
        if (r['scenes'],r['protocol'],r['full_split_covered'],r['predictions'][name]['sha256'])!=(12146,'v1',True,summary['forecast_sha256']):
            raise ValueError('A v1 paired comparator was not a full true same-split actor')
        arrays[name]=per_scene(doc.parent,r,name)
        records[name]={'v1':summary}
    roster=read(OLD/'ab-cpu-exact-replay/accepted.json')['roles']['A']['official']['v2']['cpu_exact']['native_receipt']
    base=TASK/roster
    log=per_scene(base.parent,read(base),'v1-e25-a33').log_name
    if not all(a.index.equals(log.index) for a in arrays.values()):raise ValueError('NAVSIM cohorts do not match')

    def paired(values,logs,seed):
        groups,i,s=np.unique(logs,return_inverse=True,return_counts=True)
        rng=np.random.default_rng(seed)
        draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
        diff=values
        accum=np.stack([np.bincount(i,weights=x) for x in diff.T],axis=1)
        bounds=np.quantile((draws@accum)/(draws@s)[:,None],(.025,.975),axis=0).T
        return [{'delta':float(x),'ci95':ci.tolist()} for x,ci in zip(diff.mean(0),bounds,strict=True)]

    v1_log=log.str.rsplit('_',n=2).str[0].to_numpy()
    v1stats={name:paired(100*(arrays['vision-hard'].score-arrays[name].score).to_numpy()[:,None],v1_log,271871)[0]
             for name in NAMES[1:]}
    worlds=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),worlds,worlds)
    hard_docs={NAMES[0]:chosen['navhard']['native'],NAMES[1]:fixed['native_NavHard']['native'],NAMES[2]:reactive['native']}
    hard_preds={NAMES[0]:chosen['navhard']['prediction']['sha256'],NAMES[1]:fixed['native_NavHard']['prediction']['sha256'],
                NAMES[2]:reactive['forecast_sha256']}
    values={}
    for name,item in hard_docs.items():
        doc=checked(item)
        meta=read(doc)
        if ((meta['scenes'],meta['groups'],meta['hard_mapping_sha256'],meta['binding_sha256'])!=
             (5912,225,digest(HARD_MAPPING),digest(BINDING)) or not meta['full_split_covered'] or meta['predictions'][name]['sha256']!=hard_preds[name]):
            raise ValueError('Incomplete or different native patched-state NavHard')
        values[name]=100*official_rows(doc.parent,meta,name,set(worlds),mapping)
        records[name]['NavHard']={k:meta['models'][name][k] for k in METRICS}
        records[name]['NavHard_receipt']=item
    path=checked(hard_docs['vision-hard'])
    labels=pd.read_csv(path.parent/'vision-hard/per-scene.csv.gz',dtype={'token':str},usecols=['token','log_name']).set_index('token').log_name
    hard_log=np.array([labels[a].rsplit('_',2)[0] for a,b in mapping])
    if (len(set(v1_log)),len(set(hard_log)))!=(44,34):raise ValueError('Changed physical recording populations')
    hardstats={name:{k:row for k,row in zip(METRICS,paired(values['vision-hard']-values[name],hard_log,271872),strict=True)} for name in NAMES[1:]}
    unchanged(ROOT/'fixed-paired.json',{'exploratory':bind(ROOT/'accepted.json'),'records':records,'paired_v1':v1stats,
              'paired_NavHard':hardstats,'NAVTEST':12146,'NavHard_groups':225,'NavHard_requests':5912,
              'source_C_confirmation_failed_before_independent_exploration':True})
    print(records,v1stats,hardstats,flush=True)


if __name__=='__main__':summarize()
