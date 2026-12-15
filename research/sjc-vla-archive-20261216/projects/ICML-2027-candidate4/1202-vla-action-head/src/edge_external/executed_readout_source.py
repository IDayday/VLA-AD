"""Precompute unchanged actual CPU proposal distributions and lock the matched source data."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from bc_g2_teacher_source import OUT as CONTINUATION, PLAN as EXPOSURES, SEEDS, TASK, digest, read, utc, verify, write
from executed_readout import ARMS, BC, RULE, Actor, audit, averaged, legal, output

OUT=TASK/'runtime/edge-external/executed-readout-training'
PLAN=TASK/'research/edge-train-executed-readout.md'
FROZEN=OUT/'frozen-source.json'
BUNDLE=CONTINUATION/'observations'
TARGETS=CONTINUATION/'targets.npz'
SOURCE=OUT/'menu'
REPLAY_ORDER=271863


def inputs():
    lock=read(EXPOSURES)
    verify(TARGETS,lock['teacher_and_recorded_targets'])
    proof=read(BUNDLE/'complete.json')
    if proof['design']!=digest(EXPOSURES) or proof['rows']!=49286:
        raise ValueError('Use the exact matched source demonstration bundle')
    with np.load(TARGETS,allow_pickle=False) as z:
        target={k:z[k] for k in z.files}
    data=[np.load(BUNDLE/f'{key}.npy',mmap_mode='r',allow_pickle=False) for key in ('z','query','aux')]
    return lock,target,data


def batch(data,ids):
    visual,query,aux=[torch.from_numpy(np.asarray(values[ids])) for values in data]
    return visual.view(torch.bfloat16),query.view(torch.bfloat16),aux


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    lock=read(EXPOSURES)
    sig={'plan':digest(PLAN),'source_targets_and_roster':digest(EXPOSURES),'original_B':digest(BC),
         'all_initial_reference_and_optimizer_states':lock['same_seed_optimizer_proof'],'seeds':SEEDS,
         'original_eligible_rule':RULE,'source_sequence':REPLAY_ORDER,'original_rows_per_arm':49286,
         'same_batch':32,'same_learning_rate':3.2e-5,'same_AdamW_weight_decay':.015,
         'same_updates':1541,'epochs':1,'actual_output_dtype':'float32 with no TF32; frozen proposal distribution computed as in CPU deployment',
         'training_arms':ARMS,'ordinal_labels':'Four matched supervision placements and target sources; common original three references in every arm.',
         'fixed_credit_assignment':'Actual CPU detached original hard selection, exact differentiable Torch blend, no gradient to candidate index.'}
    if not FROZEN.exists():
        write(FROZEN,sig)
    if read(FROZEN)!=json.loads(json.dumps(sig)):
        raise ValueError('Frozen parameter or source design changed')


@torch.inference_mode()
def precompute(small):
    freeze()
    torch.set_num_threads(6)
    stamp=read(FROZEN)
    lock,target,data=inputs()
    n=stamp['original_rows_per_arm']
    if not small:
        signature=read(BUNDLE/'complete.json')
        for k,v in signature['files'].items():
            verify(BUNDLE/f'{k}.npy',v)
    if small:
        indices=np.asarray([0,1,17475,17476,22595,22596,24643,24644])
    else:
        indices=np.arange(n)
    model=Actor(BC)
    p=np.empty((len(indices),64,8,3),dtype=np.float32)
    scores=np.empty((len(indices),64,2),dtype=np.float32)
    slots=np.empty(len(indices),dtype=np.int64)
    reference=np.empty((len(indices),8,3),dtype=np.float32)
    actual=np.empty((len(indices),8,3),dtype=np.float32)
    worst=0.; old_max=0.; began=monotonic()
    for lo in range(0,len(indices),48):
        ids=indices[lo:lo+48]
        real=batch(data,ids)
        obs=model.model.observations(*real)
        proposed,conf=model.model.proposals(*obs)
        q=conf.sigmoid().numpy()
        trajectories=proposed.numpy()
        allowed,tie=legal(q)
        direct=[member(*obs) for member in model.references]
        ref,cmd,slot=output(trajectories,allowed,tie,direct,model.core)
        dst=slice(lo,lo+len(ids))
        r,a=ref.numpy(),cmd.numpy()
        worst=max(worst,audit(trajectories,q,r,a,slot))
        if small:
            old_max=max(old_max,float(np.max(np.abs(a-model(*real).numpy()))))
            if old_max>8e-6:
                raise ValueError('Actual same-frame original BC differs from this joint differentiable branch')
        p[dst],scores[dst],slots[dst],reference[dst],actual[dst]=trajectories,q,slot,r,a
    where=OUT/('smoke-menu' if small else 'menu')
    where.mkdir(exist_ok=True)
    files={}
    for key,value in dict(poses=p,scores=scores,base_index=slots,references=reference,commands=actual,indices=indices).items():
        path=where/f'{key}.npy'
        with path.with_suffix('.partial').open('wb') as f:
            np.save(f,value,allow_pickle=False)
        path.with_suffix('.partial').replace(path)
        files[key]=digest(path)
    write(where/'complete.json',{'source_frozen':digest(FROZEN),'rows':len(indices),'files':files,
          'full_actual_native_b_epsilon_and_on_device_math_worst_abs':worst,
          'independent_original_B_actor_worst_abs':old_max if small else None,
          'feature_binding':digest(BUNDLE/'complete.json'),'cpu_temperature_no_change':True,
          'teacher_targets_compared_during_menu_build':False,'measured_seconds':monotonic()-began,
          'engineering_real_source_tokens':target['tokens'][indices].tolist() if small else None})
    print('source menus',len(indices),worst,old_max,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('freeze','small','all'))
    op=cli.parse_args().action
    if op=='freeze':
        freeze()
    else:
        precompute(op=='small')
