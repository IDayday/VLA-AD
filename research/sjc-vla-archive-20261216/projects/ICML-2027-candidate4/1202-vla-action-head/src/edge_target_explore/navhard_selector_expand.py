"""Grow the source panel only after the fixed pilot sees sparse real command opportunities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from anchor_explore import TASK, read, unchanged
from bc_expand import array,atomic_file,bind,mapper
from navhard_selector_actor import paths,combine_hard
import navhard_selector_fit as fit
from navhard_selector_source import LOCK as PILOT, ROLE, ROOT as FIRST
from navhard_six_drivor_actor import DrivoRCommittee


ROOT=FIRST/'expanded'
LOCK=ROOT/'frozen.json'
COUNTS={'A':2048,'B':512,'C':512}
PREVIEW={'A':4096,'B':512,'C':512}
SPLITS={'A':'fit','B':'design','C':'confirm'}
ROWS=TASK/'runtime/edge-full-controls/source-v1'
SEED=271836


def prepare():
    initial=FIRST/'pilot-accepted.json'
    truth=read(initial)
    if not truth['expanded_source_replay_warranted']:
        return False
    if LOCK.is_file():return True
    prior=read(PILOT)
    all_tokens=array('TRAIN','token').astype(str)
    all_logs=array('TRAIN','session').astype(str)
    sample={}
    for role in ROLE:
        i=np.load(ROWS/f'{SPLITS[role]}-rows.npy',allow_pickle=False)
        pilot=read(TASK/prior['source'][role]['forecasts']['path'])['population']['tokens']
        available=set(pilot)
        recordings={}
        for j in i:
            if all_tokens[j] not in available:
                recordings.setdefault(all_logs[j],[]).append(int(j))
        assigned={key:sorted(rows,key=lambda k:hashlib.sha256(f'{SEED}/{role}/{all_tokens[k]}'.encode()).digest())
                  for key,rows in recordings.items()}
        order=sorted(assigned,key=lambda x:hashlib.sha256(f'{SEED}/{x}'.encode()).digest())
        drawn=[]
        for depth in range(max(map(len,assigned.values()))):
            drawn.extend(v[depth] for key in order if (v:=assigned[key]) and len(v)>depth)
            if len(drawn)>=PREVIEW[role]:break
        chosen=np.array(drawn[:PREVIEW[role]],dtype=np.int64)
        if (len(set(chosen))!=PREVIEW[role] or np.isin(all_tokens[chosen],pilot).any()
                or set(recordings)!=set(all_logs[chosen])):
            raise ValueError('This source expansion must preserve recording and holdout coverage')
        sample[role]={'input_rows':chosen.tolist(),'new_frames_per_role':COUNTS[role],
                      'recordings':sorted(recordings),'same_old_recording_roles_but_new_tokens':True,
                      'train_strata':'1024 natural + 1024 causal disagreement' if role=='A' else 'natural'}
        (ROOT/'source'/role).mkdir(parents=True,exist_ok=True)
    if any(set(sample[role]['recordings']) & set(sample[earlier]['recordings']) for i,role in enumerate(ROLE) for earlier in ROLE[:i]):
        raise ValueError('Recording leakage across fit and independent calibration or confirmation')
    unchanged(LOCK,{'early_pilot':bind(initial),'older_source_contract':bind(PILOT),'source':sample,
             'frozen_committee':prior['frozen_committee'],'seed':SEED,
             'training_no_target_or_external_labels':True,'selector_fit_same_budget_across_modes':160})
    return True


@torch.inference_mode()
def capture_rows(rows):
    torch.set_num_threads(1)
    m=mapper('TRAIN')
    aux=array('TRAIN','aux')
    plan=read(LOCK)
    committee=DrivoRCommittee(plan['frozen_committee'])
    options=np.empty((len(rows),3,8,3),dtype=np.float32)
    for lo in range(0,len(rows),32):
        ids=rows[lo:lo+32]
        obs=m.gather(ids)
        z,q,h=obs['z'],obs['query'],torch.from_numpy(aux[ids])
        for j in range(len(ids)):
            options[lo+j]=paths(committee,z[j:j+1],q[j:j+1],h[j:j+1])[0]
    return options


def capture(role):
    if not prepare():return
    lock=read(LOCK)
    cohort=lock['source'][role]
    ids=np.asarray(cohort['input_rows'],dtype=np.int64)
    m=mapper('TRAIN')
    partitions=np.array_split(np.argsort(m.coordinates[ids,0]),10)
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context('spawn')) as pool:
        collected=list(pool.map(capture_rows,(ids[ix] for ix in partitions)))
    output=np.concatenate(collected,axis=0)[np.argsort(np.concatenate(partitions))]
    if output.shape!=(len(ids),3,8,3) or not np.isfinite(output).all():
        raise ValueError('Missing executed command options for source expansion')
    if role=='A':
        y=output[:, :, :, :2]
        pairs=np.linalg.norm(y[:,:,None]-y[:,None],axis=-1).max(axis=(1,2,3))
        random=np.arange(1024)
        # Remainder uses only current output disagreement. No labels inform this enrichment.
        remaining=np.arange(1024,len(ids))
        per_log=array('TRAIN','session').astype(str)[ids[remaining]]
        registry={g:remaining[np.flatnonzero(per_log==g)[np.argsort(-pairs[remaining[per_log==g]],kind='stable')]].tolist()
                  for g in sorted(set(per_log))}
        balanced=[]
        for k in range(max(map(len,registry.values()))):
            balanced.extend(rows[k] for rows in registry.values() if len(rows)>k)
            if len(balanced)>=1024:break
        selection=np.r_[random,balanced[:1024]]
    else:
        selection=np.arange(len(ids))
    ids=ids[selection]
    commands=output[selection]
    tokens=m.tokens[ids].astype(str)
    sessions=array('TRAIN','session')[ids].astype(str)
    if len(set(tokens))!=COUNTS[role] or set(sessions)!=set(cohort['recordings']):
        raise ValueError('Selected source geometry panel is incomplete')
    folder=ROOT/'source'/role
    f=folder/'captured.npz'
    atomic_file(f,lambda io:np.savez(io,commands=commands,mixture=combine_hard(commands),tokens=tokens,sessions=sessions))
    unchanged(folder/'capture.json',{'manual_inputs':bind(LOCK),'actual_commands':bind(f),
                                    'frames':len(tokens),'recordings':len(set(sessions)),
                                    'source_VLM_cache':m.plan_sha,'before_any_source_scoring':True})
    print(role,len(tokens),len(set(sessions)),flush=True)


def rerun_phase(name):
    if not prepare():return
    def writer(path, data):
        if path.name=='pilot-accepted.json':
            data={**data,'stage':'expanded A 2048 + B 512 + C 512 with independent recorded groups',
                  'original_pilot':read(LOCK)['early_pilot'],'tested_modes_have_identical_update_budget':True}
        return unchanged(path,data)
    original_contract=fit.contract
    def expanded_contract():
        previous=ROOT/'fit-contract.json'
        if not previous.exists():
            return original_contract()
        data=read(previous)
        if data['training']!=bind(Path(fit.__file__)) or data['frozen_source_and_roles']!=bind(LOCK):
            raise ValueError('Saved native source contract changed before same-budget refit')
        return data
    with patch.multiple(fit, ROOT=ROOT,LOCK=LOCK,prepare=lambda:read(LOCK),unchanged=writer,contract=expanded_contract):
        {'features':fit.features,'fit':fit.fit}[name]()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','capture','features','fit'))
    p.add_argument('--role',choices=ROLE)
    a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='capture':capture(a.role)
    else:rerun_phase(a.phase)
