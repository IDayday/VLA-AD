"""Label actual frozen NavHard candidate programs on genuine independent source recovers."""

import argparse
import concurrent.futures
import os
import multiprocessing
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from gtrs_teacher_source import TASK, digest, read, verify, write
import offset_native_cache as native

OUT=native.OUT
ROLE=('fit','design')
FROZEN=OUT/'actual-policy-sources.json'
TARGET=TASK/'runtime/edge-target-explore'
SOURCE=TASK/'src/edge_target_explore'
BANK=('joint-e40-a00','six-hard-mean','v1-e25-a17')
REFERENCE='proposal-ensemble-se2-mean'
EXPERT='captured_native_G2'
ARMS=(*BANK,REFERENCE,EXPERT)
BASE='six-hard-mean'


def freeze():
    from importlib.util import module_from_spec,spec_from_file_location
    path=SOURCE/'navhard_selector_actor.py'
    spec=spec_from_file_location('native_offset_same_navhard_bank',path)
    actor=module_from_spec(spec)
    spec.loader.exec_module(actor)
    if actor.BANK!=BANK:
        raise ValueError('The exactly frozen causal selector bank differs from the declared source labels')
    roots=(
        TARGET/'navhard-six-drivor/policies/joint-e40-a00.json',
        TARGET/'six-hard-closure/policy.json',
        TARGET/'navhard-six-drivor/policies/v1-e25-a17.json',
        native.OBS_B,
    )
    selected={k:read(p) for k,p in zip(ARMS,roots,strict=False)}
    if (selected[BANK[0]]['rule']!={'column':'joint','epsilon':.004,'alpha':0.}
            or selected[BANK[1]]['alpha']!=0. or selected[BANK[2]]['rule']!={'column':'v1','epsilon':.0025,'alpha':1/6}
            or selected[BANK[0]]['source']!=selected[BANK[2]]['source']
            or selected[BANK[1]]['original_weights']['sha256']!=digest(native.OBS_B)):
        raise ValueError('A previously registered exact target readout was modified')
    config={'bank':list(BANK),'actual_menu':native.bind(path),'readout_policies':{k:native.bind(p) for k,p in zip(ARMS,roots,strict=False)},
            'drivor_committee':native.bind(SOURCE/'navhard_six_drivor_actor.py'),
            'BC_hard_plugin':native.bind(SOURCE/'six_hard_mean_actor.py'),'final_B_plugin':native.bind(Path(__file__).with_name('proposal_ensemble_actor.py')),
            'native_g2_reference':'reuse signed expert trajectory from same true feature capture for each side; seed20261122',
            'recording_source':native.bind(native.ROSTER),'controls_from_same_true_feature':True,
            'same_yaw_xy_clock_across_arms':True,'scope':'source stage only. Not official NavHard two-stage or v1.'}
    gate=read(OUT/'gate/complete.json')
    if gate['passed']!=4 or gate['recordings']!=4:
        raise ValueError('Source labels require accepted true input native-replay gate')
    config['source_native_gate']=native.bind(OUT/'gate/complete.json')
    if FROZEN.exists() and read(FROZEN)!=config:
        raise ValueError('Previously sealed actual menu cannot change')
    if not FROZEN.exists():
        write(FROZEN,config)
    return config


def signed(signature):
    p=Path(signature['path'])
    verify(p,signature['sha256'])
    return p


def inputs(role):
    authority=read(FROZEN)
    epochs=read(signed(authority['recording_source']))
    manifest,records=native.roster(role)
    if native.bind(manifest)!=epochs['signed_rosters'][role]:
        raise ValueError('Different real physical observation membership')
    choices=epochs['source_roles'][role]
    if len(set(choices))!=len(choices) or len(choices)!={'fit':128,'design':64}[role]:
        raise ValueError('Exact source pilot cohort size changed')
    return authority,records,choices


@torch.inference_mode()
def export(role,smoke=False):
    config,records,ids=inputs(role)
    torch.set_num_threads(1)
    if smoke:
        ids=ids[:3]
    sigma,observations=native.capture(role)
    sys.path.insert(0,str(SOURCE))
    from navhard_selector_actor import paths,load_module

    factory=load_module('source_offset_registered_committee',signed(config['drivor_committee']))
    control=load_module('source_offset_registered_bc_hard',signed(config['BC_hard_plugin']))
    b_model=load_module('source_offset_registered_final_B',signed(config['final_B_plugin']))
    actual=config['readout_policies']
    joint=signed(actual[BANK[0]])
    committee=factory.DrivoRCommittee(read(joint)['source'])
    B=b_model.load_policy(signed(actual[REFERENCE]))
    ports=[
       factory.load_policy(joint),control.load_policy(signed(actual[BANK[1]])),
       factory.load_policy(signed(actual[BANK[2]])),
    ]
    table={k:np.full((len(ids),2,8,3),np.nan,np.float32) for k in ARMS}
    max_error={k:0. for k in BANK}
    written_inputs=[]
    for i,j in enumerate(ids):
        observed=records[j]
        binding={'role':role,'capture_row':j,'recording':observed['recording'],'sides':{}}
        for q,state in enumerate(native.SCOPES):
            row=observed[state]
            binding['sides'][state]={**row,'exact_feature_axis':q,'image_front_sha256':observed['front_sha'][q],
                                    'exact_source_observation_us':observed['initial_states'][q]['timestamp']}
            z,query,aux=native.model_inputs(observations,j,state)
            x=paths(committee,z,query,aux)[0]
            for k,out in zip(BANK,x,strict=True):
                table[k][i,q]=out
            table[REFERENCE][i,q]=B(z,query,aux)[0].numpy()
            table[EXPERT][i,q]=observations['expert'][j,q]
            if i in (0,7,16):
                for k,out,actor in zip(BANK,x,ports,strict=True):
                    error=float(np.abs(out-actor(z,query,aux)[0].numpy()).max())
                    max_error[k]=max(error,max_error[k])
        written_inputs.append(binding)
    if any(not np.isfinite(score).all() for score in table.values()) or max(max_error.values())>1e-6:
        raise ValueError('Shared true observation menu differs from exactly frozen actual deployments')
    folder=OUT/(f'{role}-real-input-smoke' if smoke else role)
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/'issued-commands.npz'
    with p.with_suffix('.pending').open('wb') as w:
        np.savez_compressed(w,indices=np.asarray(ids),**table)
    p.with_suffix('.pending').replace(p)
    write(folder/'forecasts.json',{'role':role,'n':len(ids),'commands':native.bind(p),'true_features':native.bind(sigma),
                'policy_sources':native.bind(FROZEN),'same_independently_loaded_actual_readout_max':max_error,
                'causal_side_order':list(native.SCOPES),'matched_command_keys':list(ARMS),'exact_observation_binding':written_inputs})
    print(role,len(ids),max_error,flush=True)


_SETTINGS=None


def setup():
    global _SETTINGS
    _SETTINGS=native.runtime()(2,navhard=True)


def evaluate_case(item):
    home,row,issued,identity,index=item
    path=home/f"{row['moved']['token']}.json"
    if path.is_file():
        existing=read(path)
        if existing['forecast_lock']==identity and existing['source_index']==index and existing['status']=='SOURCE_NATIVE_EVALUATED':
            for value in existing['states'].values():
                signed(value['exact_cache'])
            return existing
        raise ValueError(f'Stale existing source {path}')
    try:
        first={s:native.build(row,s,_SETTINGS,home/'cache') for s in native.SCOPES}
        result={}
        for i,side in enumerate(native.SCOPES):
            payload=first[side][0]
            result[side]={k:native.play(payload,issued[k][i],_SETTINGS,trace=False) for k in ARMS}
        control={}
        for k in BANK:
            control[k]=native.play(first['clean'][0],issued[k][1],_SETTINGS,trace=False)
        row_data={'status':'SOURCE_NATIVE_EVALUATED','policy_scores':result,'wrong_parent_cache_diagnostic':control,
                  'states':{s:r[1] for s,r in first.items()},'source_index':index,'real_parent':row['clean']['token'],
                  'real_offset':row['moved']['token'],'recording':row['recording'],'recorded_physical_offset_m':row['offset_m'],
                  'forecast_lock':identity}
        write(path,row_data)
        return row_data
    except (KeyError,ValueError,AttributeError,AssertionError,IndexError) as err:
        # Keep reproducible failure accounting rather than silently substituting a parent cache.
        issue={'status':'SOURCE_NATIVE_REJECTED','source_index':index,'real_parent':row['clean']['token'],
               'real_offset':row['moved']['token'],'recording':row['recording'],
               'forecast_lock':identity,'exception':type(err).__name__,'reason':str(err)}
        write(path.with_suffix('.rejected.json'),issue)
        return issue


def evaluate(role):
    config,records,ids=inputs(role)
    where=OUT/role
    f=where/'forecasts.json'
    forecasts=read(f)
    if forecasts['policy_sources']!=native.bind(FROZEN):
        raise ValueError('Frozen actual menu changed')
    candidates=signed(forecasts['commands'])
    with np.load(candidates,allow_pickle=False) as arrays:
        if arrays['indices'].tolist()!=ids:
            raise ValueError('False group membership in sealed real commands')
        cache=[{k:np.array(arrays[k][i],copy=True) for k in ARMS} for i in range(len(ids))]
    out=where/'native-scores'
    out.mkdir(exist_ok=True,parents=True)
    links=native.bind(f)
    items=[(out,records[i],x,links,i) for i,x in zip(ids,cache,strict=True)]
    mark=monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(12,len(os.sched_getaffinity(0))),
                                               initializer=setup,mp_context=multiprocessing.get_context('spawn')) as pool:
        products=list(pool.map(evaluate_case,items,chunksize=2))
    accepted=[r for r in products if r['status']=='SOURCE_NATIVE_EVALUATED']
    rejected=[r for r in products if r['status']!='SOURCE_NATIVE_EVALUATED']
    collected=[]
    for match in accepted:
        p=out/f"{match['real_offset']}.json"
        collected.append(native.bind(p))
    write(where/'accepted.json',{'population':len(ids),'native_pair_succeeded':len(accepted),'recordings':len(set(r['recording'] for r in accepted)),
                                  'failed_exact_pair':rejected,'rows':collected,'actor_forecasts':links,'wall_time':monotonic()-mark})
    print(role,len(accepted),len(rejected),flush=True)


def report():
    from source_clearance_screen import recording_bootstrap
    table={}
    bank_size=len(BANK)
    for role in ROLE:
        where=OUT/role
        proof=read(where/'accepted.json')
        rows=[read(signed(x)) for x in proof['rows']]
        if not rows:
            table[role]={'source_chronological_pop':proof,'coverage':native.bind(where/'accepted.json'),'measurements':None}
            continue
        clusters=np.asarray([p['recording'] for p in rows])
        s={which:np.array([[r['policy_scores'][which][k]['source_Diagnostic_noEC'] for k in ARMS] for r in rows])
           for which in native.SCOPES}
        wrong=np.array([[r['wrong_parent_cache_diagnostic'][k]['source_Diagnostic_noEC'] for k in BANK] for r in rows])
        phase={}
        for k,a in s.items():
            best=a[:,:bank_size].max(1)
            b=a[:,BANK.index(BASE)]
            phase[k]={'observations':len(a),'means_noEC':dict(zip(ARMS,a.mean(0).tolist(),strict=True)),
                   'best_available_3_minus_frozen_6BC_hard':{'mean':float(np.mean(best-b)),
                      **(recording_bootstrap(best-b,clusters) if len(set(clusters))>1 else {'recordings':1,'ci95':None}),'gain_over_0_03':int(((best-b)>.03).sum())},
                   'best_name_counts':dict(zip(BANK,np.bincount(a[:,:bank_size].argmax(1),minlength=bank_size).tolist(),strict=True))}
        offset=s['moved'][:,:bank_size]
        wrong_change=offset.argmax(1)!=wrong.argmax(1)
        errors=np.abs(offset-wrong)
        phase['wrong_parent_cache_uses_exact_same_ego_frame_command']={'top_candidate_changes':int(wrong_change.sum()),
              'mean_abs_score_gap':dict(zip(BANK,errors.mean(0).tolist(),strict=True)),
              'score_error_gt_0_05':dict(zip(BANK,(errors>.05).sum(0).tolist(),strict=True))}
        table[role]={'source_chronological_pop':proof,'coverage':native.bind(where/'accepted.json'),'measurements':phase}
    write(OUT/'source-offset-actual-action-labels.json',{'conditions':table,'actual_deployment_bank':native.bind(FROZEN),
         'gate':native.bind(OUT/'gate/complete.json'),'retained_for_selector_training_only':'No NavHard TEST membership, no target score projected back.'})
    print({k:v['measurements'] for k,v in table.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('freeze','export','evaluate','report','smoke'))
    p.add_argument('--role',choices=ROLE)
    o=p.parse_args()
    if o.step in ('export','evaluate','smoke'):
        {'export':export,'evaluate':evaluate,'smoke':lambda r:export(r,True)}[o.step](o.role)
    else:
        {'freeze':freeze,'report':report}[o.step]()
