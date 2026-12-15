"""Actual official v2 consequences of A3 driving, not old G candidate scores.

Three saved slots are a scoring convenience: native G Base, A3 Base, and the
frozen main-choice A3 policy. They are NOT an extra selection/Oracle library.
"""
from pathlib import Path
import argparse
import concurrent.futures
import multiprocessing
import os
import sys
import time
import uuid
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path[:0]=[str(B16/'frozen/train_v1'),'/mnt/workspace/compute-pool']


def prepare(scope):
    source=ROOT/f'cache/S210_211_A_direct_v2/{scope}/rank00/COMPLETE.json' if scope=='DSW' else ROOT/f'cache/S210_211_A_direct_v2/{scope}/COMPLETE.json'
    record=read(source);array=np.load(record['result']['path']);ids=array['indices']
    if scope=='formal':assert np.array_equal(ids,np.arange(115434))
    folder=ROOT/f'evaluation/S210_211_v1/{scope}';folder.mkdir(parents=True,exist_ok=False)
    for key in ['indices','trajectories','main_expert']:np.save(folder/(key+'.npy'),array[key])
    source_inputs=ROOT/'cache/S210_211_A_direct/INPUTS.json'
    save(folder/'INPUTS.json',dict(status='FROZEN_ACTUAL_A3_DRIVING_GRADE_INPUTS',scope=scope,
        generated_plans=ref(source),model_and_choice_identity=ref(source_inputs),
        arrays={key:str((folder/(key+'.npy')).resolve()) for key in ['indices','trajectories','main_expert']},
        physical_inputs=ref(B16/'resources/PHYSICAL_INPUTS.json'),no_new_G_or_A_execution_here=True,
        ordinary_policies=['S210_A3_Base','S211_A3_frozen_main_choice'],no_Oracle_or_policy_reselection=True))
    print('A_DIRECT_GRADING_INPUTS_READY',scope,len(ids),flush=True)


def initialize(path):
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('A_direct_grade/'+str(os.getpid()),'v2')
    import b13_v2_fast_score
    b13_v2_fast_score.initialize()
    global SOURCE,PLANS,CASES,WHERE,SCORE,DESTINATION
    SOURCE=read(path);proof=read(SOURCE['physical_inputs']['path'])
    CASES=read(proof['cases']['path'])['cases']
    PLANS=np.load(SOURCE['arrays']['trajectories'],mmap_mode='r')
    ids=np.load(SOURCE['arrays']['indices']);WHERE={int(index):i for i,index in enumerate(ids)}
    SCORE=b13_v2_fast_score.score_bundle
    DESTINATION=Path(path).parent


def grade_one(index):
    case=CASES[index];position=WHERE[index]
    records=[dict(arm=f'0:{policy+1}',noise=n,trajectory=np.array(PLANS[position,policy,n]))
             for policy in range(2) for n in range(5)]
    result=SCORE(dict(case=case,records=records));base=result['Base'];first=base[0]
    states=np.zeros((3,5,*first['states'].shape),np.float64)
    terms=np.zeros((3,5,3));components=np.zeros((3,5,6))
    weighted=np.zeros((3,5,len(first['weighted_metrics'])));weights=np.zeros_like(weighted);multiplicative=np.zeros((3,5))
    def place(policy,n,value):
        states[policy,n]=value['states'];terms[policy,n]=value['terms'];components[policy,n]=value['components']
        weighted[policy,n]=value['weighted_metrics'];weights[policy,n]=value['weighted_weights']
        multiplicative[policy,n]=value['multiplicative']
    for n,value in enumerate(base):
        assert abs(value['conditional_ePDMS']-case['base_own'][n])<1e-8
        place(0,n,value)
    for record in result['records']:
        policy=int(record['arm'].split(':')[1]);place(policy,record['noise'],record['policy'])
    assert np.isfinite(states).all() and np.isfinite(components).all()
    folder=DESTINATION/'cases'/case['token'];folder.mkdir(parents=True,exist_ok=True)
    # Preserve any interrupted orphan file; publish a unique artifact only.
    path=folder/('OUTPUTS_'+uuid.uuid4().hex+'.npz')
    np.savez(path,states=states,terms=terms,components=components,
             weighted_metrics=weighted,weighted_weights=weights,multiplicative=multiplicative)
    output=dict(status='COMPLETE_ACTUAL_A3_DIRECT_POLICY_SCENE',index=index,token=case['token'],
        population=case['population'],previous=case['previous'],start_time=first['start_time'],
        result=ref(path),source_inputs=ref(DESTINATION/'INPUTS.json'),
        Base_records_reused_only_as_reference=True,A3_policy_states_freshly_simulated=True)
    save(folder/'COMPLETE.json',output)
    return index


def score(args):
    manifest=ROOT/f'evaluation/S210_211_v1/{args.scope}/INPUTS.json';source=read(manifest)
    ids=np.load(source['arrays']['indices'])[args.shard::args.world]
    physical=read(source['physical_inputs']['path']);cases=read(physical['cases']['path'])['cases']
    folder=manifest.parent;pending_ids=[];done=0
    for i in ids:
        receipt=folder/'cases'/cases[int(i)]['token']/'COMPLETE.json'
        if receipt.exists():
            old=read(receipt);assert old['index']==int(i) and old['source_inputs']==ref(manifest)
            assert ref(old['result']['path'])==old['result'];done+=1
        else:pending_ids.append(int(i))
    iterator=iter(pending_ids)
    from poollib.monitor import progress
    with concurrent.futures.ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn'),
                                               initializer=initialize,initargs=(manifest,)) as executor:
        active={}
        for _ in range(min(2*args.workers,len(pending_ids))):
            i=next(iterator);active[executor.submit(grade_one,i)]=i
        while active:
            finished,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                i=active.pop(future);assert future.result()==i;done+=1
                try:j=next(iterator)
                except StopIteration:pass
                else:active[executor.submit(grade_one,j)]=j
            if os.getenv('COMPUTE_POOL_RUN_DIR'):progress(done,len(ids),'S210_S211_actual_v2_scoring')
    assert done==len(ids)
    marker=folder/f'workers/rank{args.shard:03d}/COMPLETE.json'
    save(marker,dict(status='COMPLETE_A3_DIRECT_POLICY_SCORE_SHARD',shard=args.shard,world=args.world,
        scenes=len(ids),source_inputs=ref(manifest),actual_A3_scoring=True))
    print('A_DIRECT_POLICY_SCORE_SHARD_COMPLETE',args.scope,args.shard,done,flush=True)


def aggregate():
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('A_direct_aggregate','v2')
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    import pandas as pd
    folder=ROOT/'evaluation/S210_211_v1/formal';source=read(folder/'INPUTS.json')
    markers=[read(folder/f'workers/rank{r:03d}/COMPLETE.json') for r in range(48)]
    assert sum(r['scenes'] for r in markers)==115434 and all(r['world']==48 for r in markers)
    physical=read(source['physical_inputs']['path']);cases=read(physical['cases']['path'])['cases']
    meta=read(b13_common.NV/'resources/DATA.json');by_token={case['token']:i for i,case in enumerate(cases)}
    inputs=read(source['model_and_choice_identity']['path']);baseline=read(inputs['baseline']['path'])
    choices=np.load(source['arrays']['main_expert']);plans=np.load(source['arrays']['trajectories'],mmap_mode='r')
    native=np.load(read(baseline['feedback']['path'])['arrays']['trajectories'],mmap_mode='r')
    totals=np.zeros((115434,3,5));component_means=np.zeros((115434,3,5,6));geometry=np.zeros((115434,2,5,2))
    def one(i):
        case=cases[i];d=read(folder/'cases'/case['token']/'COMPLETE.json')
        assert d['index']==i and d['source_inputs']==ref(folder/'INPUTS.json') and d['A3_policy_states_freshly_simulated']
        assert ref(d['result']['path'])==d['result'];z=np.load(d['result']['path']);terms=z['terms']
        if case['previous']:
            pd_=read(folder/'cases'/case['previous']/'COMPLETE.json');p=np.load(pd_['result']['path'])
            gap=d['start_time']-pd_['start_time'];assert 0<gap<.55;overlap=round(gap/.1)
            current=z['states'][...,:-overlap,:];past=p['states'][...,overlap:,:];T=current.shape[-2]
            ec=ego_is_two_frame_extended_comfort(current.reshape(-1,T,current.shape[-1]),
                 past.reshape(-1,T,past.shape[-1]),np.arange(T)*.1).reshape(3,5)
            score=terms[:,:,0]+ec*(terms[:,:,1]-terms[:,:,0]);p.close()
        else:score=terms[:,:,2].copy()
        assert np.isfinite(score).all() and abs(score[0]-np.asarray(case['base_own'])).max()<1e-8
        components=z['components'].copy();z.close()
        selected=int(choices[i]);g=np.stack([native[i,0],native[i,selected]])
        xy=np.linalg.norm(plans[i,...,:2]-g[...,:2],axis=-1).mean(-1)
        yaw=plans[i,...,2]-g[...,2];heading=np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))).mean(-1)
        return i,score,components,np.stack([xy,heading],-1)
    # Bound I/O and retained futures rather than eagerly loading 115k bundles.
    with concurrent.futures.ThreadPoolExecutor(16) as executor:
        active={executor.submit(one,i):i for i in range(32)};next_i=32;completed=0
        while active:
            finished,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                active.pop(future);i,score,components,geo=future.result()
                totals[i]=score;component_means[i]=components;geometry[i]=geo;completed+=1
                if next_i<115434:active[executor.submit(one,next_i)]=next_i;next_i+=1
            if os.getenv('COMPUTE_POOL_RUN_DIR'):
                from poollib.monitor import progress
                progress(completed,115434,'A_direct_joint_policy_aggregation')
    # Separate official aggregation from the saved term/EC reconstruction on
    # each new actual A3 policy, including adjacent states from that policy.
    official_errors=[];selected_ids=[i for i,c in enumerate(cases) if c['previous']][:16]
    from b13_v2_metric import ec as scalar_ec
    for policy in [1,2]:
        for noise in range(5):
            direct=[]
            for i in selected_ids:
                d=read(folder/'cases'/cases[i]['token']/'COMPLETE.json');z=np.load(d['result']['path'])
                pd_=read(folder/'cases'/cases[i]['previous']/'COMPLETE.json');p=np.load(pd_['result']['path'])
                row=dict(start_time=d['start_time'],ego_simulated_states=z['states'][policy,noise],
                    weighted_metrics=z['weighted_metrics'][policy,noise].copy(),
                    weighted_metrics_array=z['weighted_weights'][policy,noise].copy(),
                    multiplicative_metrics_prod=float(z['multiplicative'][policy,noise]))
                previous=dict(start_time=pd_['start_time'],ego_simulated_states=p['states'][policy,noise])
                row['two_frame_extended_comfort']=scalar_ec(row,previous);direct.append(row);z.close();p.close()
            expected=compute_final_scores(pd.DataFrame(direct))['score'].to_numpy()*100
            error=float(abs(expected-totals[selected_ids,policy,noise]).max());assert error<1e-8;official_errors.append(error)
    result=folder/'FULL_POLICIES.npz';np.savez(result,indices=np.arange(115434),scores=totals,
        components=component_means,geometry_to_same_branch_G=geometry,main_expert=choices)
    populations={}
    for population in ['TRAIN','TUNE','TEST']:
        ids=np.asarray(meta['indices'][population]);main=read(Path(baseline['scorer']['path']).parent/'evaluation'/population/'COMPLETE.json')
        main_scores=np.load(main['result']['path'])['selected_per_noise']
        sessions=np.asarray([meta['rows'][int(i)]['session'] for i in ids]);unique=np.unique(sessions)
        comparison=[]
        for policy,label in [(1,'S210_A3_Base'),(2,'S211_A3_frozen_main_choice')]:
            value=totals[ids,policy];difference=(value-main_scores).mean(1)
            sums=np.asarray([difference[sessions==ss].sum() for ss in unique]);counts=np.asarray([(sessions==ss).sum() for ss in unique])
            draws=np.random.default_rng(20261116).integers(0,len(unique),(5000,len(unique)))
            ci=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
            groups={}
            base_quality=totals[ids,0].mean(1)
            for name,mask in [('keep_Base',choices[ids]==0),('intervened',choices[ids]!=0),
                              ('low_Base',base_quality<70),('middle_Base',(base_quality>=70)&(base_quality<=90)),('high_Base',base_quality>90)]:
                if np.any(mask):groups[name]=dict(scenes=int(mask.sum()),ePDMS=float(value[mask].mean()),
                    delta_native_Base=float((value[mask]-totals[ids[mask],0]).mean()),
                    delta_main=float((value[mask]-main_scores[mask]).mean()))
            comparison.append(dict(policy=label,ePDMS=float(value.mean()),per_noise=value.mean(0).tolist(),
                delta_native_Base=float((value-totals[ids,0]).mean()),delta_main=float(difference.mean()),
                session_paired_main_95pct=ci,official_six_component_means=component_means[ids,policy].mean((0,1)).tolist(),
                mean_XY_error_to_same_branch_G=float(geometry[ids,policy-1,:,0].mean()),
                mean_circular_heading_error_to_same_branch_G=float(geometry[ids,policy-1,:,1].mean()),groups=groups))
        populations[population]=dict(scenes=len(ids),native_G_Base_ePDMS=float(totals[ids,0].mean()),
                                     frozen_main_ePDMS=float(main_scores.mean()),policies=comparison)
    save(ROOT/'accepted/S210_S211_A_DIRECT_V1.json',dict(
        status='PASS_S210_S211_COMPLETE_ORDINARY_ACTUAL_A3_DRIVING',populations=populations,
        result=ref(result),source_inputs=ref(folder/'INPUTS.json'),noises=list(range(5)),
        frozen_main_choices_exact=True,no_new_training_or_reselection=True,
        actual_new_A3_simulated_states_and_full_policy_EC=True,
        official_aggregation_max_error=max(official_errors),
        native_Base_reproduced_all_115434=True,no_Oracle_claim=True,
        A_not_reused_as_G_prefix=True,no_claim_other_training_seeds=True))
    print('A_DIRECT_TWO_FULL_ORDINARY_POLICIES_ACCEPTED',populations,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','score','aggregate'])
    p.add_argument('--scope',default='formal');p.add_argument('--shard',type=int,default=0)
    p.add_argument('--world',type=int,default=1);p.add_argument('--workers',type=int,default=10);a=p.parse_args()
    prepare(a.scope) if a.action=='prepare' else score(a) if a.action=='score' else aggregate()
