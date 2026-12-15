"""Measure exact same-slot native supervision before and after the actual BC pull."""

import argparse
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_actor import Actor
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import SOURCE, array, atomic_file, bind, mapper, verified_npy
from bc_modes_actor import blend, distance
from bc_permutation_actor import eligibility
from readout import apply


BASE = TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
ROOT = TASK/'runtime/edge-target-explore/post-interpolation-interactions'
PLAN = TASK/'research/edge-post-interpolation-interactions.md'
PILOT = TASK/'research/edge-post-interpolation-pilot.md'
NATIVE = TASK/'src/score_candidates.py'
METRICS = ('no_at_fault_collisions','time_to_collision_within_bound','ego_progress')
SOURCE_SEED = 271625
KEEP = 8
FULL_ROWS = 1024
EPS = 1e-7


def lock():
    base = read(BASE)
    if base['rule'] != {'column':'joint','epsilon':.008,'alpha':1/3,'reference':'bc-mean'}:
        raise ValueError('Use the exact existing behavior-cloned B execution rule')
    authority = {'plan':bind(PLAN),'pilot':bind(PILOT),'run':bind(Path(__file__)),'B':bind(BASE),'native':bind(NATIVE),
                 'source':bind(SOURCE/'complete.json'),'pilot_rows':FULL_ROWS,'source_sample_seed':SOURCE_SEED,
                 'retained_max':KEEP,'pass_if_better_episodes_at_least':20,'pass_if_original_recordings_at_least':10,
                 'retain_progress_fraction':.95,'original_B_and_actual_B_verified_each_scene':True}
    unchanged(ROOT/'frozen.json',authority)
    return base,bind(ROOT/'frozen.json')


def candidates(paths, logits, anchor, rule):
    admitted=eligibility(logits,rule)
    cost=distance(paths,anchor[:,None])+1e-7*(1-logits.mean(-1))
    rank=np.argsort(np.where(admitted,cost,np.inf),axis=1,kind='stable')
    groups=[]
    for i,ordered in enumerate(rank):
        take=[]
        seen=set()
        for position in ordered:
            if not admitted[i,position]:
                break
            command=paths[i,position].tobytes()
            if command not in seen:
                take.append(position)
                seen.add(command)
            if len(take)==KEEP:
                break
        groups.append(take)
    sizes=np.array([len(v) for v in groups],dtype=np.int64)
    if np.any(sizes<1):
        raise ValueError('Every observation must have an original deployed candidate')
    keep=np.array([row[0] for row in groups])[:,None]
    indices=np.broadcast_to(keep,(len(paths),KEEP)).copy()
    for i,row in enumerate(groups):
        indices[i,:len(row)]=row
    r=np.arange(len(paths))
    original=paths[r[:,None],indices]
    reference=np.broadcast_to(anchor[:,None],original.shape)
    blended=blend(original.reshape(-1,8,3),reference.reshape(-1,8,3)).reshape(original.shape)
    full=apply(np.concatenate((paths,anchor[:,None]),axis=1),logits,rule)
    if not np.array_equal(full,blended[:,0]):
        raise ValueError('Slot zero after interpolation differs bitwise from the deployed B actual command')
    return indices,sizes,admitted.sum(1),original,blended


def panel(smoke):
    setup, registration=lock()
    torch.set_num_threads(2)
    required=4 if smoke else FULL_ROWS
    data=mapper('TRAIN')
    meta=read(SOURCE/'complete.json')
    subset=verified_npy(SOURCE,meta,'fit-rows.npy')
    valid=array('TRAIN','token').astype(str)
    sessions=array('TRAIN','session').astype(str)
    grouped=defaultdict(list)
    for row in subset:
        grouped[sessions[row]].append(int(row))
    def order(text):
        return sha256(f'{SOURCE_SEED}:{text}'.encode()).hexdigest()
    bucket=[sorted(grouped[k],key=lambda i:order(valid[i])) for k in sorted(grouped,key=order)]
    picks=np.array([rows[j] for j in range(max(map(len,bucket))) for rows in bucket if j<len(rows)][:required])
    if len(picks)!=required or not smoke and len(set(sessions[picks]))!=85:
        raise ValueError('Input panel failed to cover source A recordings')
    model=Actor(BASE)
    packs=[]
    states=array('TRAIN','aux')
    with torch.inference_mode():
        for off in range(0,len(picks),24):
            sub=picks[off:off+24]
            z=data.gather(sub)
            observed=model.model.observations(z['z'],z['query'],torch.from_numpy(states[sub]))
            p,q=model.model.proposals(*observed)
            reference=model.core.decode(model.core.encode(torch.stack([r(*observed) for r in model.references],dim=1)).mean(1))
            packs.append(candidates(p.numpy(),q.sigmoid().numpy(),reference.numpy(),setup['rule']))
    slots,counts,raw_count,physical,actual=(np.concatenate([part[i] for part in packs]) for i in range(5))
    destination=ROOT/('engineering' if smoke else 'A')
    menu=destination/'commands.npz'
    destination.mkdir(parents=True,exist_ok=True)
    inputs={'tokens':valid[picks],'recordings':sessions[picks],'poses':np.concatenate((physical,actual[:,::-1]),axis=1),
            'candidate_ids':np.broadcast_to(np.arange(2*KEEP),(required,2*KEEP)),
            'positions':picks,'slots':slots,'counts':counts,'eligible_count':raw_count,'observed_speed':states[picks,16]}
    if not menu.is_file():
        atomic_file(menu,lambda f:np.savez_compressed(f,**inputs))
    else:
        with np.load(menu,allow_pickle=False) as old:
            if set(old.files)!=set(inputs) or any(not np.array_equal(old[k],x) for k,x in inputs.items()):
                raise ValueError('Existing same-slot source command menu changed')
    changed=np.linalg.norm((actual-physical)[...,:2],axis=-1).max(-1)
    valid_slot=np.arange(KEEP)[None]<counts[:,None]
    same_scene=np.linalg.norm((actual-actual[:,:1])[...,:2],axis=-1).max(-1)
    sizes=np.bincount(counts,minlength=KEEP+1)
    receipt={'signed':registration,'commands':bind(menu),'source_features':data.plan_sha,'scenes':len(picks),
             'recordings':len(set(sessions[picks])),'eligible_menu_counts':sizes.tolist(),'valid_original_interpolated_pairs':int(counts.sum()),
             'duplicates_or_truncation_dropped':int((raw_count-counts).sum()),
             'interpolation_changes_over_half_meter':int(((changed>.5)&valid_slot).sum()),
             'alt_actual_commands_over_half_meter':int(((same_scene>.5)&valid_slot).sum()),
             'episodes_with_an_alternative_over_half_meter':int(np.any((same_scene>.5)&valid_slot,axis=1).sum()),
             'baseline_bitwise_parity':True}
    unchanged(destination/'geometry.json',receipt)
    print(receipt,flush=True)


def native(protocol,smoke):
    _,registration=lock()
    home=ROOT/('engineering' if smoke else 'A')
    commands=home/'commands.npz'
    bound=read(home/'geometry.json')
    if bound['commands']!=bind(commands) or bound['signed']!=registration:
        raise ValueError('Native input differs from the exact registered physical actions')
    dest=home/protocol
    if not dest.exists():
        with TemporaryDirectory(dir=home) as directory:
            candidate=Path(directory)/protocol
            subprocess.run([sys.executable,'-Bu',str(NATIVE),'--protocol',protocol,'--split','TRAIN',
                            '--input',str(commands),'--output',str(candidate),'--batch-size',str(2*KEEP),
                            '--workers','1' if smoke else '12','--verify-per-scene',str(2*KEEP if smoke else 2)],
                            cwd=TASK,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},check=True)
            candidate.rename(dest)


def review(ids,comparison,report):
    original,actual,mask,recordings,speed=comparison
    safe_orig=(original[...,:2]>=1-EPS).all(-1)
    safe_actual=(actual[...,:2]>=1-EPS).all(-1)
    b1=~safe_actual[:,0]
    okay=(actual[...,:2]>=actual[:,:1,:2]-EPS).all(-1)
    better=(actual[...,:2]>actual[:,:1,:2]+EPS).any(-1)
    progressing=actual[...,2]>=.95*actual[:,:1,2]-EPS
    alternative=mask&okay&better&progressing
    possible=alternative.any(1)&b1
    diagnostics={}
    for label,g in (('all',np.ones(len(ids),bool)),('actual_B_fails_NC_or_TTC',b1),('causal_speed_under_2mps',speed<2)):
        area=mask&g[:,None]
        subset=g&possible
        n=int(g.sum())
        if not n:
            diagnostics[label]={'scenes':0}
            continue
        source=(original>=1-EPS)
        execution=(actual>=1-EPS)
        diagnostics[label]={'scenes':n,'recordings':len(set(recordings[g])),'candidate_pairs':int(area.sum()),
                            'B_failures':int((g&b1).sum()),'B_failure_with_improving_alternative':int(subset.sum()),
                            'recordings_with_an_improving_alternative':len(set(recordings[subset])),
                            'both_safety_metrics_original_safe_actual_fails':int((area&safe_orig&~safe_actual).sum()),
                            'both_safety_metrics_original_fails_actual_safe':int((area&~safe_orig&safe_actual).sum()),
                            'individual':{m:{'original_safe_actual_fails':int((area&source[...,j]&~execution[...,j]).sum()),
                                             'original_fails_actual_safe':int((area&~source[...,j]&execution[...,j]).sum())}
                                          for j,m in enumerate(METRICS[:2])},
                            'original_B_progress':float(original[g,0,2].mean()),
                            'actually_executed_B_progress':float(actual[g,0,2].mean()),
                            'original_menu_progress':float(original[...,2][area].mean()),
                            'actually_executed_menu_progress':float(actual[...,2][area].mean())}
    source = report['max_error_by_metric']
    study = {'coverage':diagnostics,'native_values':list(METRICS),'units':'Original NAVSIM local episode scores, range [0,1]',
             'singleton_checks':report['verified'],'native_absolute_parity_errors':{m:source[m] for m in METRICS},
             'improvable_tokens':ids[possible].tolist(),'failed_B_tokens':ids[b1].tolist()}
    return study


def summarize(smoke):
    _,registration=lock()
    home=ROOT/('engineering' if smoke else 'A')
    file=home/'commands.npz'
    shape=read(home/'geometry.json')
    with np.load(file,allow_pickle=False) as data:
        keys,recordings,commands,counts,speed=(data[k] for k in ('tokens','recordings','candidate_ids','counts','observed_speed'))
    mask=np.arange(KEEP)[None]<counts[:,None]
    result={}
    for protocol in ('v1','v2'):
        folder=home/protocol
        proof=folder/'complete.json'
        info=read(proof)
        if (info['input_sha256']!=digest(file) or info['protocol']!=protocol or info['scenes']!=len(keys)
                or info['verified']!=len(keys)*(2*KEEP if smoke else 2)
                or any(digest(folder/k)!=h for k,h in info['files_sha256'].items())
                or not np.array_equal(np.load(folder/'tokens.npy'),keys)
                or not np.array_equal(np.load(folder/'candidate_ids.npy'),commands)):
            raise ValueError('Incomplete signed original/actual source replay')
        native_values=np.load(folder/'metrics.npy')
        axes=[info['metric_names'].index(m) for m in METRICS]
        basis=native_values[...,axes]
        original,actual=basis[:,:KEEP],basis[:,KEEP:][:,::-1]
        if np.max(abs(original[~mask]-np.broadcast_to(original[:,:1],original.shape)[~mask]),initial=0.)>1e-10 or np.max(
                abs(actual[~mask]-np.broadcast_to(actual[:,:1],actual.shape)[~mask]),initial=0.)>1e-10:
            raise ValueError('Batch size or repeated candidate changed original singleton-style progress/metrics')
        result[protocol]={'signature':bind(proof),**review(keys,(original,actual,mask,recordings,speed),info)}
    support=result['v2']['coverage']['all']
    passed=support['B_failure_with_improving_alternative']>=20 and support['recordings_with_an_improving_alternative']>=10
    selected={'registered':registration,'geometry':bind(home/'geometry.json'),'native':result,'source_scenes':len(keys),
              'gate':('DSW_ENGINEERING_ONLY' if smoke else 'CONTINUE_MATCHED_LABEL_TRAINING' if passed else 'STOP_INSUFFICIENT_SOURCE_OPPORTUNITY'),
              'progress_rule':'Per-action maximum of cache reference and action masked progress; no other menu candidate',
              'terminal_score_fields':{'v1':'score','v2_no_EC':'score_no_ec'},'physics_record':shape['commands']}
    unchanged(home/'opportunity.json',selected)
    print(selected['gate'],{k:x['coverage'] for k,x in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','export','v1','v2','summarize'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.action in ('v1','v2'):
        native(args.action,args.smoke)
    elif args.action=='prepare':
        lock()
    else:
        {'export':panel,'summarize':summarize}[args.action](args.smoke)
