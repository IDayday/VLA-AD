"""Independent full-population/selection acceptance and eleven training metrics."""
from b21_common_v1 import *
import argparse


def arithmetic(probe):
    phases=probe['phases']
    return {kind:sum(int(row[kind]) for row in phases.values()) for kind in ['registered_kernel_FLOPs','estimated_scalar_FLOPs']}


def metrics(group,cfg):
    import numpy as np
    workflow=Path(cfg['workflow_root']);frozen=read(workflow/'F_FROZEN_SELECTION.json');rows=[]
    probes={'A':ROOT/'engineering/A_DSW_FLOPS_V3.json','F':ROOT/'engineering/F_DSW_PROFILE_V1.json'}
    key='g1' if group=='G1_FULL_REFERENCE' else 'g2'
    aliases=read(ROOT/'resources/preprocessing_recovery_v4/COMPLETE.json')['aliases']
    f_dag=next(row for row in read(ROOT/'resources/A_PREDICTION_AND_F_FORMAL_DAG_V1.json')['groups'] if row['group']==group)
    tasks={'A':aliases[f'b21_{key}_native_DIRECT3_A_four_epochs_v3'],'F':f_dag['F']}
    for stage,location,updates,valid,trainable,total,scenes in [
        ('A',workflow/'runs'/cfg['name']/'formal',4096,131072,33742467,34332676,32768),
        ('F',workflow/'scorers'/cfg['name']/'formal',5364,343252,5800966,6092038,85813)]:
        path=location/'B21_COST_AND_COURSE_ACCEPTANCE.json';value=read(path)
        assert not value['engineering_only'] and value['world']==16 and value['completed_epochs']==4
        assert value['global_optimizer_updates']==updates and value['valid_scene_exposures']==valid
        assert value['updated_parameters']==trainable and value['total_resident_parameters']==total
        assert value['executed_scene_exposures']==(131072 if stage=='A' else 343296)
        probe=read(probes[stage]);per_rank_step=arithmetic(probe)
        loop={key:int(number)*16*updates for key,number in per_rank_step.items()}
        setup_registered=0;setup_estimated=0
        if stage=='F':
            position=read(ROOT/'engineering/F_FROZEN_POSITION_AND_INFERENCE_FLOPS_V1.json')['frozen_position_forward']
            multiplier=scenes*16//4  # Four scene short probe, all TRAIN replicated on each rank.
            setup_registered=int(position['registered_kernel_FLOPs']*multiplier)
            setup_estimated=int(position['estimated_scalar_FLOPs']*multiplier)
        peak=value.get('peak_GPU_allocated_bytes',value.get('peak_GPU_bytes'));assert peak is not None and peak>0
        selected_epochs=4 if stage=='A' else frozen['epoch']
        rank_costs=[read(row['path']) for row in value['rank_costs']];assert len(rank_costs)==16
        selected_loop_wall=sum(max(row['epoch_metrics'][epoch]['loop_wall_seconds'] for row in rank_costs) for epoch in range(selected_epochs))
        selected_steps=selected_epochs*(1024 if stage=='A' else 1341)
        task=tasks[stage];started=read(POOL/'claims'/task/'STARTED.json');ended=read(POOL/'results'/(task+'.json'))
        assert ended['status']=='COMPLETE' and len(ended['allocation']['devices'])==16
        occupied=(datetime.datetime.fromisoformat(ended['time'])-datetime.datetime.fromisoformat(started['time'])).total_seconds()
        rows.append(dict(stage=stage,source=ref(path),allocated_GPU_hours=16*occupied/3600,
            pool_task=task,pool_allocated_wall_seconds=occupied,model_launch_measured_GPU_hours=value['allocated_GPU_hours'],
            training_wall_seconds=value['wall_seconds'],training_loop_wall_seconds=value['training_loop_wall_seconds'],
            training_FLOPs=loop['registered_kernel_FLOPs']+loop['estimated_scalar_FLOPs']+setup_registered+setup_estimated,
            registered_training_loop_FLOPs=loop['registered_kernel_FLOPs'],estimated_training_loop_scalar_FLOPs=loop['estimated_scalar_FLOPs'],
            frozen_neural_setup_registered_FLOPs=setup_registered,frozen_neural_setup_estimated_scalar_FLOPs=setup_estimated,
            training_FLOPs_includes_required_frozen_neural_setup=True,not_hardware_measured_FLOPs=True,MAC_FLOPs=2,
            peak_GPU_allocated_bytes=peak,peak_GPU_reserved_bytes=value['peak_GPU_reserved_bytes'],
            trainable_parameters=trainable,total_resident_parameters=total,frozen_parameters=value['frozen_parameters'],
            global_optimizer_updates=updates,completed_epochs=4,unique_training_scenes=scenes,
            valid_scene_exposures=valid,executed_scene_exposures=value['executed_scene_exposures'],candidate_exposures=valid*33,
            global_valid_scenes_per_second=value['global_valid_scenes_per_second'],mean_step_seconds=value['mean_step_seconds'],
            measured_rank_CPU_seconds=value['CPU_seconds'],
            CPU_measurement_scope='sum of recorded rank process deltas, excluding pre-counter interpreter imports; allocation reservation time is separate',
            selected_weight_training_prefix=dict(epochs=selected_epochs,updates=selected_steps,training_loop_wall_seconds=selected_loop_wall,
                registered_training_loop_FLOPs=int(per_rank_step['registered_kernel_FLOPs'])*16*selected_steps,
                estimated_training_loop_scalar_FLOPs=int(per_rank_step['estimated_scalar_FLOPs'])*16*selected_steps,
                full_course_validation_selection_cost_not_discarded=True,
                partial_epoch_save_overhead_not_arbitrarily_prorated=True),
            short_probe=ref(probes[stage])))
    schema=read(ROOT/'resources/TRAINING_METRIC_SCHEMA_V1.json')
    for row in rows:
        missing=[key for key in schema['required_fields'] if key not in row]
        assert not missing,(row['stage'],missing)
    out=ROOT/group/'costs';out.mkdir(parents=True,exist_ok=True)
    save(out/'TRAINING_METRICS.json',dict(status='PASS_B21_ELEVEN_TRAINING_DIMENSIONS_AND_PREFIX_FULL_COURSE_SPLIT',
        time=stamp(),group=group,rows=rows,logical_FLOPs_coverage=ref(ROOT/'engineering/LOGICAL_FLOPS_COVERAGE_AUDIT_V1.json')))
    import csv
    with (out/'TRAINING_METRICS.csv').open('x',newline='') as stream:
        fields=['stage']+schema['required_fields'];writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    return ref(out/'TRAINING_METRICS.json')


def main(a):
    import numpy as np,pandas as pd
    group=a.group;cfgpath=ROOT/'configs'/(group+'.json');cfg=read(cfgpath);workflow=Path(cfg['workflow_root'])
    assert cfg['seed']==20261027 and cfg['K']==32 and cfg['course']=='DIRECT3' and cfg['lambda_fixed']==1.
    assert cfg['no_CEM'] and cfg['no_synthetic']
    frozen=read(workflow/'F_FROZEN_SELECTION.json');assert frozen['uses_TEST'] is False and frozen['all_curves_complete']
    curves=[read(row['path']) for row in frozen['all_required_TUNE']]
    assert sorted(row['epoch'] for row in curves)==list(range(5))
    best=max(curves,key=lambda row:(row['ePDMS'],-row['epoch']));assert best['epoch']==frozen['epoch'] and best['ePDMS']==frozen['TUNE_ePDMS']
    meta=read(NV/'resources/DATA.json');results={};payloads={};main_spec=read(REPRO/'METHOD_SPEC.json')
    main_evaluations=Path(main_spec['final']['receipt']['path']).parent.parent
    for population in ['TRAIN','TUNE','TEST']:
        path=workflow/f'evaluation/formal/epoch{frozen["epoch"]}/{population}/COMPLETE.json';proof=read(path)
        assert proof['status']=='PASS_B21_EXACT_SELECTED_POLICY_FULL_POPULATION' and not proof['engineering_only']
        expected=np.sort(np.asarray(meta['indices'][population],np.int64));pack=np.load(proof['result']['path'])
        assert np.array_equal(pack['indices'],expected) and pack['selected_per_noise'].shape==(len(expected),5)
        assert np.isfinite(pack['selected_per_noise']).all() and np.all((pack['choice']>=0)&(pack['choice']<=32))
        assert proof['scenes']==len(expected) and proof['choice_fixed_for_S0_S4'] and proof['exact_selected_policy_EC']
        assert abs(float(pack['selected_per_noise'].mean())-proof['ePDMS'])<1e-10
        for noise,source in enumerate(proof['CSVs']):
            assert sha(source['path'])==source['sha256'];frame=pd.read_csv(source['path'],float_precision='round_trip')
            assert np.array_equal(frame['index'].to_numpy(),expected)
            assert np.max(abs(frame['score'].to_numpy()*100.-pack['selected_per_noise'][:,noise]))<1e-8
        baseline=read(NV/'il_baseline/summary'/population/'COMPLETE.json')['mean5']['IL_BASE']
        assert abs(proof['Base_ePDMS']-baseline)<1e-10 and abs(proof['delta']-(proof['ePDMS']-baseline))<1e-10
        baseline_columns=[]
        for item in sorted(read(NV/'il_baseline/summary'/population/'COMPLETE.json')['rows'],key=lambda row:row['noise']):
            frame=pd.read_csv(item['CSV']['path'],float_precision='round_trip').sort_values('index')
            assert np.array_equal(frame['index'].to_numpy(),expected);baseline_columns.append(frame['score'].to_numpy()*100.)
        baseline_scores=np.asarray(baseline_columns).T;assert abs(float(baseline_scores.mean())-baseline)<1e-8
        main_path=main_evaluations/population/'COMPLETE.json';main_result=read(main_path)
        main_pack=np.load(main_result['result']['path']);assert np.array_equal(main_pack['indices'],expected)
        gain=(pack['selected_per_noise']-baseline_scores).mean(1);fixed_groups={}
        for name,stratifier in [('Base_S0',baseline_scores[:,0]),('Base_five_noise_mean',baseline_scores.mean(1))]:
            rows=[]
            for label,mask in [('low_lt70',stratifier<70),('middle_70_to90',(stratifier>=70)&(stratifier<90)),('high_ge90',stratifier>=90)]:
                count=int(mask.sum());rows.append(dict(group=label,scenes=count,fraction=count/len(expected),
                    Base_mean5=float(baseline_scores[mask].mean()) if count else None,
                    selected_mean5=float(pack['selected_per_noise'][mask].mean()) if count else None,
                    within_delta=float(gain[mask].mean()) if count else None,
                    population_contribution=float(gain[mask].sum()/len(expected))))
            assert abs(sum(row['population_contribution'] for row in rows)-proof['delta'])<1e-8;fixed_groups[name]=rows
        results[population]=dict(ePDMS=proof['ePDMS'],Base_ePDMS=baseline,delta=proof['delta'],scenes=len(expected),source=ref(path),
            frozen_main_ePDMS=main_result['ePDMS'],delta_frozen_main=proof['ePDMS']-main_result['ePDMS'],frozen_main=ref(main_path),
            fixed_Base_quality_groups=fixed_groups,thresholds_fixed_before_new_model_results=[70.,90.])
        payloads[population]=dict(indices=pack['indices'].copy(),scores=pack['selected_per_noise'].copy(),
            baseline=baseline_scores,main=main_pack['selected_per_noise'].copy())
    test=payloads['TEST'];base=read(NV/'il_baseline/summary/TEST/COMPLETE.json');baseline=[]
    for source in sorted(base['rows'],key=lambda row:row['noise']):
        frame=pd.read_csv(source['CSV']['path'],float_precision='round_trip').sort_values('index')
        assert np.array_equal(frame['index'].to_numpy(),test['indices']);baseline.append(frame['score'].to_numpy()*100.)
    delta=(test['scores']-np.asarray(baseline).T).mean(1);sessions=np.asarray([meta['rows'][int(i)]['session'] for i in test['indices']]);unique=np.unique(sessions)
    sums=np.asarray([delta[sessions==key].sum() for key in unique]);counts=np.asarray([(sessions==key).sum() for key in unique])
    draw=np.random.default_rng(20261121).integers(0,len(unique),(5000,len(unique)));boot=sums[draw].sum(1)/counts[draw].sum(1)
    main_delta=(test['scores']-test['main']).mean(1);main_sums=np.asarray([main_delta[sessions==key].sum() for key in unique])
    main_boot=main_sums[draw].sum(1)/counts[draw].sum(1)
    metric=metrics(group,cfg)
    save(ROOT/'acceptance'/(group+'.json'),dict(status='PASS_B21_INDEPENDENT_FULL_MODEL_AND_ELEVEN_METRICS',time=stamp(),
        group=group,config=ref(cfgpath),frozen_selection=ref(workflow/'F_FROZEN_SELECTION.json'),results=results,
        TEST_session_paired_95pct_vs_Base=np.quantile(boot,[.025,.975]).tolist(),single_training_seed=True,
        TEST_session_paired_95pct_vs_frozen_main=np.quantile(main_boot,[.025,.975]).tolist(),
        interval_is_scene_session_sampling_not_training_seed_variability=True,TRAIN_TUNE_TEST_complete=True,
        training_metrics=metric,no_new_Oracle_or_NAVHARD_or_HUGSIM_evaluation=True))
    print('B21_FULL_MODEL_INDEPENDENT_ACCEPTANCE',group,results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=['G1_FULL_REFERENCE','G2_INITIAL_ONLY']);main(p.parse_args())
