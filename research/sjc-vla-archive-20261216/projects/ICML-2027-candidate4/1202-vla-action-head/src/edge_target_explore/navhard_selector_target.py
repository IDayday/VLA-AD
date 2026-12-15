"""Use only source-qualified complete command policies on the official target schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from anchor_explore import TASK,read,unchanged,validated_score
from bc_expand import bind
import navhard_a_search as original
from navhard_selector_actor import GEOMETRY, EXTRA, Head, choose, extras, load_policy, paths
from navhard_selector_source import ROOT as SOURCE
from navhard_six_drivor_actor import DrivoRCommittee


SOURCES={'pilot':SOURCE,'expanded':SOURCE/'expanded','exploratory-vision-hard':SOURCE/'expanded'}
EXPLORATORY=TASK/'research/edge-navhard-vision-hard-target-check.md'
ACTOR=Path(__file__).with_name('navhard_selector_actor.py')
RANKS=10


def directory(phase):return SOURCE/('target-'+phase)


def register(phase):
    report=SOURCES[phase]/'pilot-accepted.json'
    evidence=read(report)
    figures=evidence['candidates_passed_independent_C']
    additional={}
    if phase=='exploratory-vision-hard':
        chosen=evidence['trained_readouts']['vision-hard']
        expected={'baseline':2,'estimated_idm_margin':.05,'expected_v1_floor':.45,'labels':'hard'}
        if figures or chosen['positive_C'] or chosen['chosen']!=expected:
            raise ValueError('Exploratory control must preserve the original source stop and exact source B thresholds')
        figures=['vision-hard']
        additional={'exploratory_plan':bind(EXPLORATORY),'original_confirmation_gate_passed':False,'no_new_training_or_target_threshold':True}
    files={name:evidence['trained_readouts'][name]['deployable'] for name in figures}
    if not 1<=len(files)<=3:
        raise ValueError('The independent source comparison did not permit a target trial')
    for record in files.values():
        if bind(TASK/record['path'])!=record:raise ValueError('Source-qualified exact policy changed')
    output=directory(phase)/'frozen.json'
    unchanged(output,{'source_authority':bind(report),'actor':bind(ACTOR),'ready_source_validated_candidates':files,
                      'A/B_role':'A trial while existing B remains unchanged','old_full_navhard':read(original.LOCK)['old_full_navhard'], **additional})
    return read(output)


class Commands:
    def __init__(self,signed):
        configs={name:read(TASK/ref['path']) for name,ref in signed['ready_source_validated_candidates'].items()}
        committee_ref=next(iter(configs.values()))['committee']
        if any(config['committee']!=committee_ref for config in configs.values()):
            raise ValueError('Target policies must all share the frozen candidate trajectories')
        self.committee=DrivoRCommittee(committee_ref)
        self.profiles={}
        for name,doc in configs.items():
            voters=[]
            for w in doc['heads']:
                weight=TASK/w['path']
                if bind(weight)!=w:raise ValueError('Changed small source selector weight')
                actor=Head()
                actor.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
                voters.append(actor.eval().requires_grad_(False))
            fd=doc['features']
            self.profiles[name]=(voters,fd['mode'],torch.tensor(fd['mean']),torch.tensor(fd['std']),doc['rule'])

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        motions=paths(self.committee,z,q,aux)
        joints,unseen,vision=extras(z,motions,aux)
        result={}
        for n,(layers,group,offset,scale,rule) in self.profiles.items():
            x=torch.cat((joints,unseen if group=='geometry' else vision),dim=1)
            inferred=(x-offset)/scale
            g,h=inferred.split((GEOMETRY,EXTRA),dim=1)
            scores=torch.stack([m(g,h) for m in layers]).mean(0)
            selected=choose(scores,rule)
            result[n]=motions[np.arange(len(motions)),selected]
        return result


@torch.inference_mode()
def infer(item):
    phase,cohort,rows=item
    m,_,aux=original.inputs(cohort)
    model=Commands(read(directory(phase)/'frozen.json'))
    torch.set_num_threads(1)
    out={name:np.empty((len(rows),8,3),np.float32) for name in model.profiles}
    for start in range(0,len(rows),32):
        q=rows[start:start+32]
        obs=m.gather(q)
        z,u,h=obs['z'],obs['query'],torch.from_numpy(aux[q])
        for i in range(len(q)):
            motions=model(z[i:i+1],u[i:i+1],h[i:i+1])
            for k,p in motions.items():out[k][start+i]=p[0]
    return rows,out


def export(phase,cohort):
    signed=register(phase)
    folder=directory(phase)
    m,tokens,aux=original.inputs(cohort)
    keys=signed['ready_source_validated_candidates']
    torch.set_num_threads(1)
    control=Commands(signed)
    probe=m.gather(np.arange(4))
    state=torch.from_numpy(np.array(aux[:4],copy=True))
    for name,record in keys.items():
        original_policy=load_policy(TASK/record['path'])
        for i in range(4):
            args=(probe['z'][i:i+1],probe['query'][i:i+1],state[i:i+1])
            if not np.array_equal(original_policy(*args).numpy().view(np.uint32),control(*args)[name].view(np.uint32)):
                raise ValueError('Shared CPU batch formation altered the original complete singleton actor')
    blocks=m.coordinates[:,0]
    work=[(phase,cohort,np.flatnonzero(np.isin(blocks,a))) for a in np.array_split(np.unique(blocks),RANKS)]
    slots={name:np.full((len(tokens),8,3),np.nan,np.float32) for name in keys}
    with ProcessPoolExecutor(max_workers=RANKS,mp_context=multiprocessing.get_context('spawn')) as pool:
        for rows,outputs in pool.map(infer,work):
            for name,p in outputs.items():slots[name][rows]=p
    baseline=read(original.ROOT/cohort/'exports.json')['unique'][original.LEADER]
    refs={original.LEADER:baseline}
    for name,p in slots.items():
        if not np.isfinite(p).all():raise ValueError('Incomplete actual causal selector action forecast')
        out=folder/cohort/(name+'.json')
        unchanged(out,dict(zip(tokens.tolist(),p.tolist(),strict=True)))
        refs[name]=bind(out)
    unchanged(folder/cohort/'exports.json',{'roles':list(keys),'rows':len(tokens),'unique':refs,
                                           'aliases':{name:name for name in refs},'source_authority':bind(folder/'frozen.json')})


def native(phase,cohort=None):
    folder=directory(phase)
    with patch.multiple(original,ROOT=folder,LOCK=folder/'frozen.json'):
        original.evaluate(cohort) if cohort else original.report()


def release(phase,action):
    folder=directory(phase)
    qualified=read(folder/'accepted.json')
    name=qualified['selected_for_A']
    if name is None:raise ValueError('None of the source-qualified complete policies reached both official A thresholds')
    study=read(folder/'frozen.json')
    foo=read(folder/'TEST/exports.json')['unique'][name]
    command=TASK/foo['path']
    if (bind(command)!=foo or foo['sha256']!=qualified['candidates'][name]['v1']['forecast_sha256'] or
        qualified['candidates'][name]['navhard']['scores']['value']<45):
        raise ValueError('No admissible causal A with this immutable output')
    model=study['ready_source_validated_candidates'][name]
    out=folder/'handoff'
    unchanged(out/'frozen.json',{'candidate':name,'official':bind(folder/'accepted.json'),'policy':model,
              'actor':bind(ACTOR),'same_NAV_prediction':foo})
    if action=='v2':
        actual=out/'v2'
        if not actual.exists():
            with TemporaryDirectory(dir=out) as tmp:
                result=Path(tmp)/'native'
                subprocess.run([sys.executable,'-Bu','src/score_policies.py','--split','TEST','--protocol','v2','--workers','16',
                    '--verify-scenes','16','--output',str(result),'--predictions',f'{name}={command}'],cwd=TASK,check=True)
                result.rename(actual)
        result=validated_score(actual/'complete.json',name,foo['sha256'],'v2')
        unchanged(out/'v2-accepted.json',{'freeze':bind(out/'frozen.json'),'v2':result})
    else:
        stage='navhard-A-selector-'+name
        opts=['--weights',str(TASK/model['path']),'--program',str(ACTOR),'--proof',str(out/'frozen.json'),'--weight-sha',model['sha256']]
        for k,args in (('freeze',opts),('infer',[]),('score',[])):
            subprocess.run(['bash','src/edge_waymo/run_extension.sh',k,stage,*args],cwd=TASK,check=True)
        artifact=TASK/'runtime/edge-waymo/extensions/heads'/stage/'dlc/accepted.json'
        official=read(artifact)
        if official['results']['paired']['count']!=479:raise ValueError('Expected all true rated Waymo cases')
        unchanged(out/'waymo-accepted.json',{'same_A':bind(out/'frozen.json'),'native':bind(artifact),'RFS_479':official['results']['paired']['rfs_overall']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scope',choices=SOURCES)
    p.add_argument('phase',choices=('prepare','export','score','report','v2','wod'))
    p.add_argument('--cohort',choices=original.KEYS)
    a=p.parse_args()
    if a.phase=='prepare':register(a.scope)
    elif a.phase=='export':export(a.scope,a.cohort)
    elif a.phase in ('score','report'):native(a.scope,a.cohort if a.phase=='score' else None)
    else:release(a.scope,a.phase)
