"""Bind eligibility and run an exploratory fixed HUGSIM panel or full population."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

from readout import RULES, TASK
sys.path.insert(0,str(TASK/'src/edge_evening'))
import hug
from transfer_new import digest, read, unchanged

ROOT=TASK/'runtime/edge-target-explore'
HOME=TASK/'runtime/edge-evening/policies'
PLUGIN=Path(__file__).with_name('hug_readout.py')
CONTROLLER='corrected_heading_v1'
CONTROL='drivor-direct-panel'


def key(token):return hashlib.sha256(('c4-target-hug-panels-271383:'+token).encode()).hexdigest()


def panel():
    base=hug.simulator_run.POPULATION;group=defaultdict(list)
    for r in read(base):group[r['dataset'],r['mode'].rsplit('_',1)[0]].append(r)
    observations=[];seen=set()
    for s in sorted(group):
        if len(observations)==16:break
        possible=[r for r in group[s] if r['reconstruction'] not in seen]
        if possible:
            r=min(possible,key=lambda p:key(p['scenario_id'])); observations.append(r);seen.add(r['reconstruction'])
    if len(observations)<16:
        rest=sorted((x for v in group.values() for x in v),key=lambda p:key(p['scenario_id']))
        for r in rest:
            if r['reconstruction'] in seen:continue
            observations.append(r);seen.add(r['reconstruction'])
            if len(observations)==16:break
    if len(observations)!=16 or len(seen)!=16 or len({r['dataset'] for r in observations})!=4:
        raise ValueError('Need 16 independent reconstructions from all four sources')
    path=ROOT/'hug-panel.json'
    unchanged(path,{'path':str(base),'frozen_full_roster':digest(base),'scenes':observations,'selection':'Existing source and difficulty strata, deterministic token hash, unique reconstructions'})
    return [r['scenario_id'] for r in observations]


def bind(arm,stage):
    if stage=='full' and arm not in read(ROOT/'hug-panel-selection.json')['full_nominations']:
        raise ValueError('This qualified identity was not selected for a full exploratory HUG run')
    if arm==CONTROL:
        if stage=='full':raise ValueError('The descriptive strict DrivoR endpoint was not nominated as a final A/B model')
        cfg={'column':'joint','epsilon':.008,'alpha':1.}; eligibility={}
    else:
        cfg=RULES[arm]; eligibility={}
        p=ROOT/'NAVTEST'
        for v in ('v1','v2'):
            mark=p/(v+'-ledger.json')
            if not mark.is_file():continue
            result=read(mark); x=result['target_search'].get(arm)
            if x and x['eligible']:
                src=p/v/'complete.json'; expected_rule=x['candidate_rule']
                if expected_rule!=cfg or digest(src)!=result['native_receipt'] or digest(p/(arm+'.json'))!=x['forecast_sha256']:
                    raise ValueError('Changed source NAV identity or output after eligibility')
                eligibility[v]={'receipt':str(src.relative_to(TASK)),'sha256':digest(src),'score':x['value']}
        if stage in ('gate','full') and not eligibility:raise ValueError('This exact actor is not eligible as A/v1 or B/v2')
    package=TASK/'delivery/edge-g2-94-92'
    files={'head':package/'predict.py','head-lock':package/'policy.json','core':package/'edge_g2_core.py','readout':Path(__file__).with_name('readout.py')}
    src={k:{'path':str(p.relative_to(TASK)),'sha256':digest(p)} for k,p in files.items()}
    name='target-'+arm; weights=HOME/name/'policy.json'; unchanged(weights,{'rule':cfg,'dependencies':src})
    unchanged(HOME/name/'hug-entry.json',{'kind':'custom','method':name,'weights':str(weights),'weights_sha256':digest(weights),
              'plugin':str(PLUGIN),'plugin_sha256':digest(PLUGIN)})
    if stage in ('gate','full'):
        lock=ROOT/'hug-locks'/name/(stage+'.json')
        if lock.is_file():
            prior=read(lock)['role_eligible']
            if any(current!=eligibility.get(v) for v,current in prior.items()):
                raise ValueError('The originally bound native qualification changed')
            eligibility=prior
        unchanged(lock,{'policy':digest(weights),'role_eligible':eligibility,'panel':digest(ROOT/'hug-panel.json')})
    return name


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','launch','worker'));parser.add_argument('controller',nargs='?',default=CONTROLLER)
    parser.add_argument('arm',nargs='?');parser.add_argument('stage',nargs='?',choices=('smoke','gate','full'));parser.add_argument('--rank',type=int,default=0)
    args=parser.parse_args(); scenes=panel()
    if args.action=='plan':return
    if args.controller!=CONTROLLER or not args.arm.startswith('target-'):
        raise ValueError('Wrong target panel invocation')
    original=args.arm.removeprefix('target-'); bind(original,args.stage)
    with patch.object(hug,'__file__',str(Path(__file__).resolve())), patch.object(hug,'gate_roster',lambda:scenes):
        (hug.launch if args.action=='launch' else hug.work)(args)


if __name__=='__main__':main()
