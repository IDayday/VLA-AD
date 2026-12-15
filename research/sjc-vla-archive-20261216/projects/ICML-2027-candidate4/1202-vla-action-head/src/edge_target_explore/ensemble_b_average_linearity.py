"""Measure the original six-head B's physical mean against the mean of actual command scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import OLD,TASK,read,digest,unchanged
from bc_expand import array,atomic_file,bind,mapper
from ensemble_hug import ACTOR,ENTRY,NAME,REAL,model
from ensemble_navhard_exact import LOCK as B_IDENTITY
from hug_readout import module


ROOT=OLD/'ensemble-b-average-linearity'
PLAN=TASK/'research/edge-six-ensemble-score-commutation.md'
SOURCE=TASK/'runtime/edge-reactive-choice/freeze.json'
LOCK=ROOT/'frozen.json'
LANES=8
N=256
SEEDS=(271011,271012,271071,271072,271073,271074)


def register():
    _,policy=model(NAME)
    audit=read(B_IDENTITY)
    if audit['HUG_HD']<.45 or audit['actor']!=bind(ACTOR) or audit['policy']!=bind(policy):
        raise ValueError('This study concerns the exact actual B that reached the full HUG goal')
    leader=read(policy)
    inputs=read(TASK/leader['freeze'])
    if digest(TASK/leader['freeze'])!=leader['freeze_sha256'] or tuple(inputs['seeds'])!=SEEDS:
        raise ValueError('The six released generated trajectories changed')
    prior=read(SOURCE)['membership']
    source={k:prior['C'][k][:N] for k in ('tokens','sessions')}
    if (len(set(source['tokens'])),len(set(source['sessions'])))!=(N,23) or set(source['sessions'])&set(prior['A']['sessions']):
        raise ValueError('Independent source recorded panel no longer matches allocation and freeze')
    receipt=TASK/'runtime/edge-full-controls/source-v1'
    role=np.load(receipt/'fit-rows.npy',allow_pickle=False)
    fit_logs=set(array('TRAIN','session').astype(str)[role])
    if len(fit_logs)!=85 or fit_logs&set(source['sessions']):
        raise ValueError('B fitting recordings and held source blend audit overlap')
    unchanged(LOCK,{'baseline':bind(B_IDENTITY),'exact_policy':bind(policy),'actor':bind(ACTOR),'model_entry':bind(ENTRY),
                    'original_allowlisted_policy':bind(REAL),'contract':bind(PLAN),'original_held_source':bind(SOURCE),
                    'source':source,'source_population':N,'recordings':23,'training_recordings_excluded':85,
                    'single_CPU_frame':True,'seed_order':list(SEEDS),'one_original_B_final_mean':True})
    return read(LOCK)


@torch.inference_mode()
def capture_part(rows):
    torch.set_num_threads(1)
    proof=read(LOCK)
    _,policy=model(NAME)
    artifact=read(policy)
    backend=module('true_six_B_for_mean_action_fairness',ACTOR)
    committee=backend.Ensemble(TASK/artifact['freeze'])
    m=mapper('TRAIN')
    hist=array('TRAIN','aux')
    result=np.empty((len(rows),7,8,3),np.float32)
    for start in range(0,len(rows),32):
        ids=rows[start:start+32]
        a=m.gather(ids)
        z,q,h=a['z'],a['query'],torch.from_numpy(hist[ids])
        for j in range(len(ids)):
            view=(z[j:j+1],q[j:j+1],h[j:j+1])
            variants,commands,_,_=committee.automatic(*view)
            output=variants[NAME]
            if commands.shape!=(1,6,8,3) or output.shape!=(1,8,3):
                raise ValueError('Need every complete same-observation actual six action')
            received,_=backend.medoid(commands)
            verified=backend.se2_mean(commands,received)
            if not np.array_equal(verified.view(np.uint32),output.view(np.uint32)):
                raise ValueError('Source simulation bank does not contain the exact B final mean')
            result[start+j,:6]=commands[0]
            result[start+j,6]=output[0]
    if not np.isfinite(result).all():raise ValueError('Invalid held source command bank')
    return result


def capture():
    frozen=register()
    tokens=np.asarray(frozen['source']['tokens'])
    m=mapper('TRAIN')
    own={str(x):i for i,x in enumerate(m.tokens)}
    indices=np.asarray([own[t] for t in tokens],dtype=np.int64)
    if not np.array_equal(array('TRAIN','session')[indices].astype(str),np.asarray(frozen['source']['sessions'])):
        raise ValueError('The held physical B observation roster changed')
    order=np.argsort(m.coordinates[indices,0])
    partitions=[indices[x] for x in np.array_split(order,LANES)]
    with ProcessPoolExecutor(max_workers=LANES,mp_context=multiprocessing.get_context('spawn')) as workers:
        generated=np.concatenate(list(workers.map(capture_part,partitions)),axis=0)[np.argsort(order)]
    ids=np.broadcast_to(np.arange(7),(N,7)).copy()
    part=ROOT/'commands.npz'
    atomic_file(part,lambda f:np.savez(f,poses=generated,tokens=tokens,candidate_ids=ids))
    unchanged(ROOT/'commands.json',{'source':bind(LOCK),'physical':bind(part),'shape':[N,7,8,3],
              'actual_commands_include_first_six_full_paths':True,'last_is_original_B_mean':True,
              'distinct_frame_local_commands':sum(len({q.tobytes() for q in x}) for x in generated),
              'real_feature_plan':m.plan_sha})


def native(version):
    path=ROOT/'commands.npz'; current=read(ROOT/'commands.json')
    if current['physical']!=bind(path) or current['source']!=bind(LOCK):raise ValueError('Changed actual physical source bank')
    final=ROOT/f'logged-{version}'
    if not final.exists():
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage=Path(tmp)/f'logged-{version}'
            args=[sys.executable,'-Bu','src/score_candidates.py','--protocol',version,'--split','TRAIN','--input',str(path),
                  '--batch-size','7','--verify-per-scene','2','--workers','16','--output',str(stage)]
            subprocess.run(args,cwd=TASK,check=True)
            stage.rename(final)


def report():
    authority=read(LOCK)
    tokens=np.asarray(authority['source']['tokens'])
    groups,ids,sizes=np.unique(authority['source']['sessions'],return_inverse=True,return_counts=True)
    rng=np.random.default_rng(271873)
    samples=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
    def one(x,eligible=None):
        weight=np.ones(len(x),dtype=bool) if eligible is None else eligible
        numerator=np.bincount(ids,weights=x*weight,minlength=len(groups))
        denominator=samples@np.bincount(ids,weights=weight,minlength=len(groups))
        if not weight.any():return {'average':None,'ci95':None,'n':0}
        valid=denominator>0
        p=(samples@numerator)[valid]/denominator[valid]
        return {'average':float(x[weight].mean()),'ci95':np.quantile(p,[.025,.975]).tolist(),'n':int(weight.sum())}
    summary={}; all_rows={}; bank=read(ROOT/'commands.json')['physical']
    for v,column in (('v1','score'),('v2_noEC','score_no_ec')):
        folder=ROOT/f'logged-{v[:2]}'
        evidence=read(folder/'complete.json')
        if (evidence['scenes']!=N or evidence['verified']!=2*N or evidence['input_sha256']!=bank['sha256']
                or evidence['candidates_per_scene']!=7 or evidence['files_sha256']['metrics.npy']!=bind(folder/'metrics.npy')['sha256']
                or not np.array_equal(np.load(folder/'tokens.npy',allow_pickle=False),tokens)):
            raise ValueError('Native source outcomes are incomplete or refer to different real commands')
        raw=np.load(folder/'metrics.npy',allow_pickle=False)
        metric=evidence['metric_names']
        score=100*raw[:,:,metric.index(column)]
        nc=raw[:,:,metric.index('no_at_fault_collisions')]
        dac=raw[:,:,metric.index('drivable_area_compliance')]
        dif=score[:,6]-score[:,:6].mean(1)
        strict_pass=(nc>=1.-1e-8)&(dac>=1.-1e-8)
        all_pass=strict_pass[:,:6].all(1)
        mean_failure=~strict_pass[:,6]
        violation=all_pass&mean_failure
        top=score[:,6]>score[:,:6].max(1)+1e-6
        bottom=score[:,6]<score[:,:6].min(1)-1e-6
        examples=[]
        for category,idx in [('maximum',int(np.argmax(dif))),('minimum',int(np.argmin(dif))),
                             *(('safe_members_failing_mean',int(x)) for x in np.flatnonzero(violation))]:
            examples.append({'criterion':category,'token':str(tokens[idx]),'source_recording':authority['source']['sessions'][idx],
                             'delta':float(dif[idx]),'score':score[idx].tolist(),'NC':nc[idx].tolist(),'DAC':dac[idx].tolist()})
        summary[v]={'native':bind(folder/'complete.json'),'mean_of_members_score':float(score[:,:6].mean()),'mean_command_score':float(score[:,6].mean()),
                    'signed_difference':one(dif),'absolute_difference':one(abs(dif)),
                    'above_all_members_fraction':one(top.astype(float)),'below_all_members_fraction':one(bottom.astype(float)),
                    'all_members_NC_and_DAC_pass':int(all_pass.sum()),'mean_failure_among_all_pass':one(mean_failure.astype(float),all_pass),
                    'NC_only_failure_among_all_individual_NC_pass':one((nc[:,6]<1.-1e-8).astype(float),(nc[:,:6]>=1.-1e-8).all(1)),
                    'DAC_only_failure_among_all_individual_DAC_pass':one((dac[:,6]<1.-1e-8).astype(float),(dac[:,:6]>=1.-1e-8).all(1)),
                    'examples':examples}
        all_rows[v]=np.stack((score,nc,dac),axis=-1)
    detail=ROOT/'matched-score-matrix.npz'
    atomic_file(detail,lambda f:np.savez(f,tokens=tokens,source_records=np.asarray(authority['source']['sessions']),**all_rows))
    unchanged(ROOT/'accepted.json',{'prematched':bind(LOCK),'commands':bind(ROOT/'commands.json'),'details':bind(detail),
                                     'N':N,'recordings':len(groups),'diagnostic_no_target_selection':True,
                                     'protocols':summary,'scope':'Independent held-source TRAIN C. v2 evaluates the single action with EC removed.'})
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','capture','v1','v2','report'))
    stage=p.parse_args().phase
    if stage in ('v1','v2'):native(stage)
    else:{'prepare':register,'capture':capture,'report':report}[stage]()
