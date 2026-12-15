"""Independent population, score, model identity and cost audit; no GPU work."""
from b21_common_v1 import *
import collections

def stage2_posttraining():
    import numpy as np
    sys.path.insert(0,str(ROOT.parent/'code'))
    from b22_neural_costs_v4 import raw_cost
    from b22_final_score_audit_v1 import baseline
    parent=ROOT.parent;meta=read(parent/'manifests/DATA_V2.json');probe=read(parent/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')
    for group in ['B22-SFT-NAT','B22-SFT-BAL','B22-GRPO-NAT','B22-GRPO-BAL']:
        folder=ROOT/'posttraining_S0COST'/group;dest=folder/'ACCEPTANCE_V1.json'
        if dest.exists():continue
        q=read(folder/'QUALIFICATION_V1.json');sel=read(folder/'SELECTION_V1.json');terminal=read(folder/'TERMINAL_V1.json')
        if terminal['status']=='MISSING_EXACT_TEST_SUBMITTED':
            path=Path(terminal['expected_result'])
            if not path.exists():continue
        elif 'source' in terminal:path=Path(terminal['source']['path'])
        else:raise AssertionError(('unhandled_E0',group))
        d=read(path);assert d['weights']==sel['selected']['weights'] and d['scenes']==12146 and d['population']=='TEST'
        a=np.load(d['scores']['path']);assert a['scores'].shape==(12146,5) and np.array_equal(a['indices'],meta['indices']['TEST'])
        assert np.isfinite(a['scores']).all() and abs(float(a['scores'].mean())-d['mean_ePDMS'])<1e-9
        edge=q['points'][-1];assert edge['first_over_boundary'] and edge['update']==q['first_over_update']
        assert all(p['cumulative_construction_GPU_hours']<=q['budget_GPU_hours'] for p in q['points'][:-1])
        ck=read(edge['checkpoint']['path']);raw=raw_cost(group)
        validation=len(q['points'])*17475*5*probe['one_native_G5_trajectory']['covered_FLOPs_including_estimates']/1e15
        training=ck['cumulative_training_FLOPs']['total_FLOPs']/1e15
        costs=dict(reference_budget_GPU_hours=q['budget_GPU_hours'],actual_construction_GPU_hours=edge['cumulative_construction_GPU_hours'],
            preparation_GPU_hours=edge['preparation_GPU_hours'],training_GPU_hours=edge['training_prefix_GPU_hours'],
            complete_TUNE_GPU_hours=edge['all_prescribed_TUNE_prefix_GPU_hours'],
            construction_PFLOPs=raw['PFLOPs']+training+validation,preparation_PFLOPs=raw['PFLOPs'],training_PFLOPs=training,
            complete_TUNE_PFLOPs=validation,budget_edge_update=edge['update'],prescribed_TUNE_points=len(q['points']),
            checkpoint_costs_not_final_selected_weight_prefix=True,search_engineering_terminal_separate=True)
        save(dest,dict(status='PASS_B22_ORIGINAL_COURSE_S0COST_RESELECT_AND_FULL_TEST',time=stamp(),
            group=group,selection=ref(folder/'SELECTION_V1.json'),qualification=ref(folder/'QUALIFICATION_V1.json'),
            TEST_source=ref(path),TEST_ePDMS=float(a['scores'].mean()),TUNE_ePDMS=sel['selected']['ePDMS'],
            selected_update=sel['selected']['update'],weights=sel['selected']['weights'],costs=costs,
            TRAIN_not_required_new_evaluation_by_stage2_plan=True,reused_TEST='source' in terminal,
            no_training_or_LR_change=True,no_TEST_selection=True))
        print('B22_S0COST_ACCEPTED',group,float(a['scores'].mean()),costs['actual_construction_GPU_hours'],flush=True)

def main():
    import numpy as np
    stage2_posttraining()
    dest=ROOT/'acceptance/REPAIR_S0_FULL_MODEL_V1.json'
    if dest.exists():return
    wf=ROOT/'REPAIR_S0/workflow_v1';freeze=read(wf/'F_FROZEN_SELECTION.json');epoch=freeze['epoch']
    paths={pop:wf/f'evaluation/formal/epoch{epoch}/{pop}/COMPLETE.json' for pop in ['TRAIN','TUNE','TEST']}
    if not all(p.exists() for p in paths.values()):return
    assert read(ROOT/'acceptance/COST_FREEZE_INDEPENDENT_V1.json')['status'].startswith('PASS_')
    sys.path.insert(0,str(ROOT.parent/'code'))
    from b22_final_score_audit_v1 import baseline
    meta=read(ROOT.parent/'manifests/DATA_V2.json');rows=[]
    for pop,path in paths.items():
        d=read(path);assert d['ordinary'] and d['exact_selected_policy_EC'] and not d['engineering_only']
        assert d['scenes']==len(meta['indices'][pop])
        pack=np.load(d['result']['path']);ids=pack['indices'];score=pack['selected_per_noise']
        assert np.array_equal(ids,meta['indices'][pop]) and score.shape==(len(ids),5) and np.isfinite(score).all()
        assert abs(float(score.mean())-d['ePDMS'])<1e-9
        assert sha(d['result']['path'])==d['result']['sha256']
        base,_=baseline(pop,meta);delta=score.mean(1)-base.mean(1);groups=[]
        for label,mask in [('Base<70',base.mean(1)<70),('70<=Base<=90',(base.mean(1)>=70)&(base.mean(1)<=90)),('Base>90',base.mean(1)>90)]:
            groups.append(dict(group=label,scenes=int(mask.sum()),delta=float(delta[mask].mean()),contribution=float(delta[mask].sum()/len(ids)),decline_fraction=float((delta[mask]<-1e-8).mean())))
        sessions=collections.defaultdict(list)
        for i,v in zip(ids,delta):sessions[meta['rows'][int(i)]['session']].append(float(v))
        sums=np.asarray([sum(v) for v in sessions.values()]);counts=np.asarray([len(v) for v in sessions.values()]);rng=np.random.default_rng(20261115);boots=[]
        for _ in range(2000):
            ix=rng.integers(len(sums),size=len(sums));boots.append(float(sums[ix].sum()/counts[ix].sum()))
        choice=np.bincount(pack['choice'],minlength=33)
        rows.append(dict(population=pop,ePDMS=float(score.mean()),Base_ePDMS=float(base.mean()),delta_Base=float(delta.mean()),
            scenes=len(ids),noises=5,per_noise=score.mean(0).tolist(),cohorts=groups,
            session_bootstrap_95_percent=np.quantile(boots,[.025,.975]).tolist(),bootstrap_not_training_seed_uncertainty=True,
            choice_counts=choice.tolist(),source=ref(path),five_noise_final_is_not_single_S0_feedback=True))
    assert abs(next(v for v in rows if v['population']=='TUNE')['ePDMS']-freeze['TUNE_ePDMS'])<1e-9
    save(dest,dict(status='PASS_B22_S0_MATCHED_REPAIR_FULL_TRAIN_TUNE_TEST',time=stamp(),rows=rows,
        configuration=ref(ROOT/'configs/REPAIR_S0_V1.json'),F_freeze=ref(wf/'F_FROZEN_SELECTION.json'),
        cost=ref(ROOT/'BUDGET_REFERENCE_S0_V1.json'),A=ref(wf/'A_READY_V1.json'),
        fixed_library=ref(W/'1113-minimal_repair_workflow_cost_batch21/G1_FULL_REFERENCE/library/v1/COMPLETE.json'),
        TRAIN_feedback_single_S0_but_final_all_populations_five_noises=True,
        TRAIN_selected_G_five_noises_actually_generated=True,no_TEST_control_of_model_or_cost=True))
    print('B22_S0_FULL_MODEL_ACCEPTED',[(r['population'],r['ePDMS']) for r in rows],flush=True)

if __name__=='__main__':main()
