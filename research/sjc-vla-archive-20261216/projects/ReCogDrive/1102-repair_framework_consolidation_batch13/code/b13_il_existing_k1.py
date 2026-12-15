"""Conditional reserve using the strongest single existing fixed expert.

The physical candidate feedback is an exact subset of the accepted native K10
cache.  Selection uses full TUNE Oracle only; all neural modules are retrained.
"""
from b13_common import *
import argparse

BASE=ROOT/'supplement_20261106_e2e/IL_v2_best_single'
FEEDBACK_BASE=BASE/'feedback'
CONTROL_LIBRARY=BASE/'CONTROL_LIBRARY.json'


def slice_candidates(value,columns,edge=False):
    import numpy as np
    return np.take(np.take(value,columns,axis=2),columns,axis=3) if edge else np.take(value,columns,axis=1)


def prepare():
    environment('reserve_IL_best_single_subset','v2');import numpy as np
    from b13_v2_policy_math import compose,oracle
    parent_path=RUN/'full_feedback/v1/K10/merged/v1/L1/COMPLETE.json';parent=read(parent_path)
    selection=read(RUN/'library_search/v1/K10/BANK_SELECTION_CANONICAL.json')
    assert parent['K']==10 and parent['dose']==1.5 and selection['families']==['centroid_D0']*10
    meta=read(NV/'resources/DATA.json');previous=np.load(parent['previous']);source={k:np.load(p,mmap_mode='r') for k,p in parent['arrays'].items()}
    tune=np.array(meta['indices']['TUNE']);where={int(i):j for j,i in enumerate(tune)};p=np.array([where.get(int(previous[i]),-1) for i in tune]);scores=[]
    for column in range(1,11):
        terms=slice_candidates(np.array(source['terms'][tune]),[0,column]);edge=slice_candidates(np.array(source['edge'][tune]),[0,column],True)
        choice,value=oracle(terms,edge,p);scores.append(dict(column=column,TUNE_subset_Oracle=float(value.mean())))
    best=max(scores,key=lambda r:(r['TUNE_subset_Oracle'],-r['column']));columns=[0,best['column']]
    atomic(BASE/'EXPERT_SELECTION.json',dict(status='FROZEN_SINGLE_EXISTING_EXPERT_BY_FULL_TUNE_ORACLE',time=stamp(),
        column=best['column'],canonical_slots=columns,original_slot=selection['slots'][best['column']],options=scores,
        uses_TEST=False,uses_TRAIN_backtest=False,criterion='Base plus one fixed expert, true five-noise fixed-scene policy Oracle including EC',
        not_an_ordinary_result=True,TUNE_already_used_for_main_method_not_new_blind_validation=True),True)
    artifact=FEEDBACK_BASE/'K1/merged/v1/L0';artifact.mkdir(parents=True,exist_ok=False);paths={}
    for name,array in source.items():
        shape=list(array.shape)
        if name=='edge':shape[2]=shape[3]=2
        else:shape[1]=2
        path=artifact/(name+'.npy');out=np.lib.format.open_memmap(path,mode='w+',dtype=array.dtype,shape=tuple(shape))
        for start in range(0,len(array),1024):out[start:start+1024]=slice_candidates(array[start:start+1024],columns,name=='edge')
        out.flush();paths[name]=str(path)
    previous_path=artifact.parent/'previous.npy';np.save(previous_path,previous)
    with np.load(parent['teacher_final']['path']) as z:
        teacher=npz(artifact/'TEACHER32.npz',indices=z['indices'],final_states=np.take(z['final_states'],columns,axis=1))
    atomic(CONTROL_LIBRARY,dict(status='FROZEN_EXISTING_NATIVE_IL_SINGLE_EXPERT_SUBSET',time=stamp(),K=1,rank=48,dose=1.5,
        candidate_column_translation=columns,source_library=parent['source_library'],source_parent=ref(parent_path),
        subset_selection=ref(BASE/'EXPERT_SELECTION.json'),no_new_operator_or_space_fitted=True,
        shared_input_and_mask_and_amplitude_unchanged=True),True)
    arrays={k:np.load(p,mmap_mode='r') for k,p in paths.items()};rows=[];checks=[];rng=np.random.default_rng(2026110604)
    for pop,indices in meta['indices'].items():
        ids=np.array(indices);lookup={int(i):j for j,i in enumerate(ids)};p=np.array([lookup.get(int(previous[i]),-1) for i in ids]);terms=np.array(arrays['terms'][ids]);edge=np.array(arrays['edge'][ids]);base=compose(terms,edge,p,np.zeros(len(ids),np.int64));choice,value=oracle(terms,edge,p)
        for trial in range(3):
            policy=rng.integers(0,2,len(ids));original=np.array(columns)[policy]
            expected=compose(np.array(source['terms'][ids]),np.array(source['edge'][ids]),p,original)
            actual=compose(terms,edge,p,policy);error=float(abs(expected-actual).max());assert error<1e-10
            checks.append(dict(population=pop,random_policy=trial,scenes=len(ids),maximum_score_error=error))
        saved=npz(artifact/(pop+'_ORACLE.npz'),indices=ids,choice=choice,selected_ePDMS=value,Base_ePDMS=base)
        rows.append(dict(population=pop,scenes=len(ids),Base_ePDMS=float(base.mean()),Oracle_ePDMS=float(value.mean()),delta=float((value-base).mean()),result=saved,not_an_ordinary_result=True,fixed_scene_choice_S0_S4=True))
    atomic(BASE/'SUBSET_IDENTITY_GATE.json',dict(status='PASS_EXISTING_IL_SINGLE_EXPERT_EXACT_POLICY_SUBSET',time=stamp(),checks=checks,
        exact_field_subset=True,no_cached_joint_scorer_scores_reused=True,teacher_states_and_physical_candidates_unchanged=True),True)
    atomic(artifact/'COMPLETE.json',dict(status='COMPLETE_B13_IL_FULL_POLICY_LIBRARY',time=stamp(),K=1,dose=1.5,scenes=115434,
        arrays=paths,previous=str(previous_path),teacher_final=teacher,rows=rows,source_library=ref(CONTROL_LIBRARY),
        source_full_feedback=ref(parent_path),official_mixed_policy_gate=ref(BASE/'SUBSET_IDENTITY_GATE.json')),True)
    atomic(BASE/'PREPARATION.json',dict(status='PREPARED_NATIVE_IL_SINGLE_EXISTING_EXPERT_FULL_CACHE',time=stamp(),
        column=best['column'],source=ref(parent_path),gate=ref(BASE/'SUBSET_IDENTITY_GATE.json'),
        no_G_trajectories_regenerated=True,no_formal_neural_model_trained=True),True)
    print('RESERVE_IL_BEST_SINGLE_SUBSET_READY',best,flush=True)


def generate():
    source=ROOT/'frozen_code/r147/b13_il_full384_workflow.py';text=source.read_text()
    text=text.replace('b13_il_fullspace_control','b13_il_existing_k1').replace('FULL384','K1BEST').replace('full384','k1best')
    text=text.replace('K10/merged','K1/merged').replace("feedback['K'] == 10","feedback['K'] == 1").replace("model['K'] == 10","model['K'] == 1")
    text=text.replace('cfg = dict(template, name=','cfg = dict(template, K=1, name=').replace('(2, 11, 8, 3)','(2, 2, 8, 3)').replace('candidates=11','candidates=2')
    text=text.replace("space_ablation='same original K10 clusters and frozen centroid family, omit D48 projection only'",
        "expert_count_ablation='Base plus strongest full-TUNE-Oracle single existing fixed expert; exact physical feedback subset; fresh A3/FH'")
    text=text.replace('formal_D48_ePDMS','formal_K10_ePDMS').replace('delta_D48','delta_K10').replace('combined_IL_supplement_report_still_required','independent_K1_report_still_required')
    path=ROOT/'code/b13_il_existing_k1_workflow.py';assert not path.exists();compile(text,str(path),'exec');path.write_text(text)
    atomic(BASE/'GENERATOR_SPECIALIZATION.json',dict(status='PREPARED_RESERVE_EXISTING_EXPERT_FRESH_WORKFLOW',time=stamp(),source=ref(source),output=ref(path),
        unchanged_native_IL_A3_and_FH_training=True,only_own_paths_and_two_candidate_shape_metadata_changed=True,no_formal_tasks_submitted=True),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate']);a=p.parse_args();globals()[a.action]()
