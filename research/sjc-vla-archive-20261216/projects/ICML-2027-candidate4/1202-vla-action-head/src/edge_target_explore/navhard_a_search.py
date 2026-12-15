"""Test whole deployable NAVSIM-v1-qualified commands on complete native NavHard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ab_cpu_exact_replay import COMPLETE as EXACT_AB
from anchor_explore import OLD, PACKAGE, TASK, digest, read, unchanged, validated_score
import bc_expand
from bc_expand import bind, mapper, array
from ensemble_navhard_exact import base_observations
from hug_readout import module
from recording_selection import per_scene


ROOT = OLD / 'navhard-a-eligibility'
PLAN = TASK / 'research/edge-navhard-a-eligibility.md'
LOCK = ROOT / 'frozen.json'
LEADER = 'v1-e25-a33'
ALT = 's271074-ungated'
TARGET = OLD / 'NAVTEST'
SEEDS = TASK / 'runtime/edge-local-consensus/seed-robustness'
COMPARATOR = OLD / 'a-navhard-exact'
SCORECARD = TASK / 'results/evening-scorecard/navsim.json'
RANKS = 10
KEYS = {'TEST':12146,'NAVHARD':5912}


def prepare():
    from hug_panel import HOME, bind as bank_policy

    if LOCK.is_file():
        proof=read(LOCK)
        if proof['program']!=bind(Path(__file__)) or proof['plan']!=bind(PLAN):
            raise ValueError('Fixed eligible policy search changed after registration')
        return proof
    led=read(TARGET/'v1-ledger.json')
    existing=TARGET/'v1/complete.json'
    result={}
    for name,item in led['target_search'].items():
        if item['value']>=94:
            folder = HOME / bank_policy(name,'smoke')
            entry=read(folder/'hug-entry.json')
            old=TARGET/(name+'.json')
            official=validated_score(existing,name,digest(old),'v1')
            if item['forecast_sha256'] != digest(old) or official['value']!=item['value']:
                raise ValueError('Old v1 candidate list changed')
            result[name]={'actor':bind(Path(entry['plugin'])),'policy':bind(Path(entry['weights'])),
                          'original_v1':official,'original_forecast':bind(old)}
    if len(result)!=9:raise ValueError('The fixed v1 candidate roster changed')
    alt=SEEDS/'TEST'/f'{ALT}.json'
    alt_native=SEEDS/'TEST/native-v1/complete.json'
    alternate=validated_score(alt_native,ALT,digest(alt),'v1')
    if alternate['value']<94:raise ValueError('Alternate generator did not meet the original v1 gate')
    sources=read(SEEDS/'frozen-policy.json')
    group=sources['generators']['271074']
    tp=TASK/group['scorer']['path']
    if group['scorer']!=group['generator'] or digest(tp)!=group['scorer']['weights']:
        raise ValueError('Alternate generator needs its own frozen technical scoring weight')
    control=read(PACKAGE/'policy.json')
    for n,k in sources['anchors'].items():
        record=control['weights'][f'drivor-v1-{n}'] if f'drivor-v1-{n}' in control['weights'] else control['weights'][f'drivor-{n}']
        if record['sha256']!=k['weights'] or digest(PACKAGE/record['path'])!=k['weights']:
            raise ValueError('Alternate generator used a different frozen three DrivoR reference')
    policy=ROOT/'alternate-policy.json'
    unchanged(policy,{'candidate_seed':271074,'rule':{'column':'joint','epsilon':.008,'alpha':1/3},
                       'source_scorer_and_proposals':bind(tp),'base_head':bind(PACKAGE/'predict.py'),
                       'readout':bind(Path(__file__).with_name('readout.py'))})
    result[ALT]={'actor':bind(Path(__file__).with_name('navhard_alt_seed_actor.py')),'policy':bind(policy),
                 'original_v1':alternate,'original_forecast':bind(alt)}
    official=read(SCORECARD)['protocols']
    history={}
    for name,row in official['v1']['models'].items():
        if row['value']<94 or name not in official['navhard']['models']:
            continue
        item=official['navhard']['models'][name]
        if row['freeze']!=item['freeze']:
            raise ValueError('The historical policy list contains mismatched configurations')
        native_path=TASK/item['native']/'complete.json'
        native=read(native_path)
        if (digest(native_path)!=item['receipt'] or (native['scenes'],native['groups'],native['protocol'])!=(5912,225,'navhard')
                or native['models'][item['arm']]['value']!=item['value']):
            raise ValueError('A historical observation lacks full original NavHard provenance')
        history[name]={'matched_identity':row['freeze'],'v1':row,'navhard':item,'native_hard':bind(native_path)}
    if len(history)!=4:raise ValueError('Original prior full eligible roster changed')
    unchanged(LOCK,{'program':bind(Path(__file__)),'plan':bind(PLAN),'A_already_exact':bind(EXACT_AB),
              'B_fixed_reaches_HUG':bind(OLD/'ensemble-navhard-exact/frozen.json'),'additional_candidates':result,
              'old_full_navhard':history,'native_A_selection':'Complete target scores; joint requirement v1>=94 and NavHard>=45'})
    return read(LOCK)


def inputs(split):
    if split=='NAVHARD':
        m,aux=base_observations()
        return m,m.tokens.astype(str),aux
    m=mapper('TEST')
    return m,array('TEST','token').astype(str),array('TEST','aux')


def actor_assets():
    registration=read(LOCK)
    def load(key):
        item=registration['additional_candidates'][key]
        paths=[TASK/item[k]['path'] for k in ('actor','policy')]
        if [bind(p) for p in paths]!=[item[k] for k in ('actor','policy')]:
            raise ValueError('The actual deployed A policy changed')
        return module('ordinal_readout_'+key,paths[0]).load_policy(paths[1])
    return load(LEADER),load(ALT),registration


@torch.inference_mode()
def part(pair):
    split,rows=pair
    torch.set_num_threads(1)
    leader,alternate,reg=actor_assets()
    current=reg['additional_candidates']
    rules={k:read(TASK/v['policy']['path'])['rule'] for k,v in current.items() if k not in (LEADER,ALT)}
    original_apply=leader.apply
    def all_rules(poses,scores,rule):
        for label,config in rules.items():
            forecasts[label][n]=original_apply(poses,scores,config)[0]
        return original_apply(poses,scores,rule)
    leader.apply=all_rules
    m,_,past=inputs(split)
    forecasts={k:np.empty((len(rows),8,3),dtype=np.float32) for k in current}
    for lo in range(0,len(rows),32):
        batch=rows[lo:lo+32]
        obs=m.gather(batch)
        z,q,state=obs['z'],obs['query'],torch.from_numpy(past[batch])
        for j in range(len(batch)):
            n=lo+j
            f=(z[j:j+1],q[j:j+1],state[j:j+1])
            forecasts[LEADER][n]=leader(*f).numpy()[0]
            forecasts[ALT][n]=alternate(*f).numpy()[0]
    return rows,forecasts


def export(split):
    locked=prepare()
    m,tokens,_=inputs(split)
    if len(set(tokens))!=KEYS[split]:raise ValueError('The held causal actor input population changed')
    blocks=m.coordinates[:,0]
    groups=[(split,np.flatnonzero(np.isin(blocks,r))) for r in np.array_split(np.unique(blocks),RANKS)]
    values={k:np.full((len(tokens),8,3),np.nan,np.float32) for k in locked['additional_candidates']}
    with ProcessPoolExecutor(max_workers=RANKS,mp_context=multiprocessing.get_context('spawn')) as pool:
        for selected,forecasts in pool.map(part,groups):
            for k,p in forecasts.items():values[k][selected]=p
    prior=read(EXACT_AB)['roles']['A']['prediction'] if split=='TEST' else {
           'path':str((COMPARATOR/(LEADER+'.json')).relative_to(TASK)),
           'sha256':read(COMPARATOR/'accepted.json')['forecast_sha256']}
    expected=read(TASK/prior['path'])
    if not np.array_equal(values[LEADER].view(np.uint32),np.asarray([expected[k] for k in tokens],np.float32).view(np.uint32)):
        raise ValueError('Shared scoring instrumentation changed the verified actor A')
    artifacts={LEADER:prior}
    physical_outputs={LEADER:values[LEADER]}
    aliases={LEADER:LEADER}
    for name,p in values.items():
        if not np.isfinite(p).all():raise ValueError('A held token lacks its real command')
        if name==LEADER:continue
        same=[a for a,u in physical_outputs.items() if np.array_equal(u.view(np.uint32),p.view(np.uint32))]
        if same:aliases[name]=same[0];continue
        out=ROOT/split/(name+'.json')
        unchanged(out,dict(zip(tokens.tolist(),p.tolist(),strict=True)))
        artifacts[name]=bind(out)
        physical_outputs[name]=p
        aliases[name]=name
    unchanged(ROOT/split/'exports.json',{'registration':bind(LOCK),'causal_plan':m.plan_sha,'rows':len(tokens),
                                        'unique':artifacts,'aliases':aliases,'shared_current_A_bitwise_checked':True})
    print(split,len(tokens),aliases,flush=True)


def evaluate(split):
    spec=read(ROOT/split/'exports.json')
    order='v1' if split=='TEST' else 'navhard'
    accepts=ROOT/split/order
    if accepts.exists():return
    with TemporaryDirectory(dir=accepts.parent) as temp:
        draft=Path(temp)/order
        argv=[sys.executable,'-Bu','src/score_policies.py','--protocol',order,'--split',split,'--workers','16','--verify-scenes','16','--output',str(draft)]
        for name,forecast in spec['unique'].items():
            if bind(TASK/forecast['path'])!=forecast:raise ValueError('Frozen exact native submission changed')
            if name!=LEADER:argv+=['--predictions',f'{name}={TASK/forecast["path"]}']
        subprocess.run(argv,cwd=TASK,check=True)
        draft.rename(accepts)


def report():
    from official import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows
    test=read(ROOT/'TEST/exports.json')
    hard=read(ROOT/'NAVHARD/exports.json')
    data=ROOT/'NAVHARD/navhard'
    hard_main=read(data/'complete.json')
    cohort=load_cohort(BINDING.read_bytes(),'NAVHARD')
    mapping=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
    baseline_path=COMPARATOR/'native/complete.json'
    legacy=read(baseline_path)
    if (hard_main['scenes'],hard_main['groups'],hard_main['hard_mapping_sha256'],hard_main['binding_sha256']) != (
        5912,225,digest(HARD_MAPPING),digest(BINDING)) or not hard_main['full_split_covered']:
        raise ValueError('An official true NavHard evaluated a different population')
    import pandas as pd
    logs=pd.read_csv(baseline_path.parent/LEADER/'per-scene.csv.gz',dtype={'token':str},usecols=['log_name','token']).set_index('token').log_name
    names,ix,counts=np.unique([logs.loc[a].rsplit('_',2)[0] for a,_ in mapping],return_inverse=True,return_counts=True)
    if len(names)!=34:raise ValueError('NavHard missed actual recording confounds')
    boot=np.random.default_rng(271507).multinomial(len(names),np.full(len(names),1/len(names)),size=10000)
    direct=100*official_rows(baseline_path.parent,legacy,LEADER,set(cohort),mapping)
    exact=read(EXACT_AB)['roles']['A']['official']['v1']['cpu_exact']
    result={}
    test_dir=ROOT/'TEST/v1'
    old_v2=Path(read(EXACT_AB)['roles']['A']['official']['v2']['cpu_exact']['native_receipt'])
    roster=per_scene((TASK/old_v2).parent,read(TASK/old_v2),LEADER).log_name
    if roster.str.rsplit('_',n=2).str[0].nunique()!=44:
        raise ValueError('Changed formal clean population recordings')
    for name,x in test['aliases'].items():
        y=hard['aliases'][name]
        proof=exact if x==LEADER else validated_score(test_dir/'complete.json',x,test['unique'][x]['sha256'],'v1')
        if x!=LEADER and not per_scene(test_dir,read(test_dir/'complete.json'),x).index.equals(roster.index):
            raise ValueError('Same full v1 population required')
        metadata,directory=(legacy,baseline_path.parent) if y==LEADER else (hard_main,data)
        if metadata['predictions'][y]['sha256']!=hard['unique'][y]['sha256']:
            raise ValueError('Stale native NavHard prediction pairing')
        values=100*official_rows(directory,metadata,y,set(cohort),mapping)
        gaps=values-direct
        errors=np.stack([np.bincount(ix,weights=u) for u in gaps.T],axis=1)
        conf=np.quantile((boot@errors)/(boot@counts)[:,None],(.025,.975),axis=0).T
        scores=metadata['models'][y]
        result[name]={'v1':proof,'navhard':{'native':bind(directory/'complete.json'),'prediction':hard['unique'][y],
                      'scores':{k:scores[k] for k in METRICS},'delta_from_current_A':{k:{'value':float(a),'ci95':b.tolist()}
                       for k,a,b in zip(METRICS,gaps.mean(0),conf,strict=True)}},
                      'passes_both':proof['value']>=94 and scores['value']>=45}
    stays=[k for k,r in result.items() if r['passes_both']]
    winner=max(stays,key=lambda k:result[k]['navhard']['scores']['value']) if stays else None
    unchanged(ROOT/'accepted.json',{'candidates':result,'selected_for_A':winner,'new_A_title_allowed_after_v2_and_WOD':winner is not None,
              'selection_uses_full_target':True,'historical_arms':read(LOCK)['old_full_navhard'],
              'NAVTEST_rows':12146,'NAVTEST_recordings':44,'NavHard_groups':225,'NavHard_scenes':5912,'NavHard_recordings':34,
              'frozen':bind(LOCK),'exports':{x:bind(ROOT/x/'exports.json') for x in ('TEST','NAVHARD')}})
    print({k:(r['v1']['value'],r['navhard']['scores']) for k,r in result.items()},winner,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','export','score','report'))
    p.add_argument('--split',choices=KEYS)
    a=p.parse_args()
    if a.phase in ('export','score'):
        {'export':export,'score':evaluate}[a.phase](a.split)
    else:
        {'prepare':prepare,'report':report}[a.phase]()
