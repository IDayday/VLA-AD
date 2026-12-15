"""Finalize all three ordinary workflows, costs, full curves, and report QA."""
from pathlib import Path
import hashlib, json, sys, subprocess, shutil

ROOT=Path(__file__).resolve().parents[1]; B16=ROOT.parent
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read, atomic, stamp


def ref(p):
    p=Path(p); return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def stage_name(task):
    if 'real16' in task: return '工程验收'
    if '_feedback_p' in task: return '原G五噪声候选反馈'
    if '_teacher_' in task: return '原生行为教师准备'
    if '_prediction_' in task: return 'A三步摘要预测'
    if '_A3_formal_' in task: return 'A四轮训练'
    if '_F_formal_' in task: return 'F训练＋内联验证／终评'
    if '_full_accept_' in task: return '最终独立验收'
    return '反馈聚合／官方评分验收'


def main():
    from s255_finalize import main as initial_numeric
    initial_numeric()
    data=read(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json')
    graph=read(ROOT/'resources/TASK_GRAPH_V1.json')
    sources=read(B16/'stage2_k32_frozen_native_scorer_v1/acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json')
    main_rows={r['population']:dict(ePDMS=r['main_ePDMS'],Base_ePDMS=r['Base_ePDMS'],
        delta_Base=r['main_ePDMS']-r['Base_ePDMS'],Oracle_ePDMS=r['reused_main_library_Oracle']['Oracle_ePDMS']) for r in sources['rows']}
    data['main_population_metrics']=main_rows
    from coverage_diagnostics_v1 import analyze
    frozen_main=read(B16/'resources/NEW_BASELINE.json')
    main_run=Path(frozen_main['scorer']['path']).parent
    data['main_conditional_coverage']=analyze(frozen_main['feedback']['path'],{pop:str(main_run/f'evaluation/{pop}/COMPLETE.json') for pop in ['TRAIN','TUNE','TEST']})
    from behavior_fidelity_v1 import analyze as behavior_fidelity
    main_prediction=read(B16/'stage2_k32_frozen_native_scorer_v1/resources/SOURCES.json')['initialization']['behavior_prediction']['path']
    data['main_behavior_fidelity']=behavior_fidelity(frozen_main['feedback']['path'],main_prediction,{pop:str(main_run/f'evaluation/{pop}/COMPLETE.json') for pop in ['TRAIN','TUNE','TEST']})
    by_seed={m['construction_seed']:m for m in graph['models']}
    for bank in data['models']:
        m=by_seed[bank['construction_seed']]; cfg=read(m['config'])
        for pop,row in bank['metrics'].items():
            row.update(delta_main=row['ePDMS']-main_rows[pop]['ePDMS'],Oracle_minus_ordinary=row['Oracle']['Oracle_ePDMS']-row['ePDMS'])
        run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
        bank['full_TUNE_curve']=[dict(epoch=e,ePDMS=read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json')['ePDMS']) for e in range(5)]
        assert bank['selected_F_epoch']==max(bank['full_TUNE_curve'],key=lambda r:(r['ePDMS'],-r['epoch']))['epoch']
        bank['conditional_coverage']=analyze(cfg['feedback'],{pop:str(run/f"epoch{bank['selected_F_epoch']}/evaluation/{pop}/COMPLETE.json") for pop in ['TRAIN','TUNE','TEST']})
        bank['behavior_fidelity']=behavior_fidelity(cfg['feedback'],str(Path(cfg['workflow_root'])/'predictions'/cfg['name']/'formal/COMPLETE.json'),{pop:str(run/f"epoch{bank['selected_F_epoch']}/evaluation/{pop}/COMPLETE.json") for pop in ['TRAIN','TUNE','TEST']})
        own=[c for c in data['costs'] if c['task'].startswith(m['prefix']+'_')]
        grouped={}
        for cost in own:
            stage=stage_name(cost['task'])
            v=grouped.setdefault(stage,dict(stage=stage,summed_task_wall_seconds=0.,allocated_GPU_hours=0.,reserved_CPU_hours=0.,tasks=[]))
            v['summed_task_wall_seconds']+=cost['wall_seconds'];v['allocated_GPU_hours']+=cost['allocated_GPU_hours'];v['reserved_CPU_hours']+=cost['reserved_CPU_hours'];v['tasks'].append(cost['task'])
        bank['stage_costs']=list(grouped.values()); bank['training_costs']=[]
        for part,kernel,task,updates in [('A','b13_v1_train',m['A3_formal_task'],4096),('F','score_ddp',m['F_formal_task'],5364)]:
            paths=sorted((ROOT/'workflow/cost_reports'/cfg['name']).glob(kernel+'_formal_rank*_pid*.json'))
            ranks=[read(p) for p in paths];assert len(ranks)==16 and {r['rank'] for r in ranks}==set(range(16))
            assert all(r['status']=='PASS_MEASURED_UNMODIFIED_KERNEL' for r in ranks)
            param=read(ROOT/f'analysis/PARAMETERS_{part}_V1.json'); queue=next(c for c in own if c['task']==task)
            bank['training_costs'].append(dict(part=part,queue_wall_seconds=queue['wall_seconds'],allocated_GPU_hours=queue['allocated_GPU_hours'],
                rank_CPU_seconds=sum(r['process_CPU_seconds'] for r in ranks),peak_single_GPU_allocated_GiB=max(r['accelerator']['peak_allocated_GiB'] for r in ranks),
                peak_single_GPU_reserved_GiB=max(r['accelerator']['peak_reserved_GiB'] for r in ranks),
                trainable_parameters=param['trainable_parameters'],total_module_parameters=param['total_parameters'],updates_full_course=updates,
                selected_prefix_updates=updates if part=='A' else bank['selected_F_epoch']*1341,
                unique_training_scenes=32768 if part=='A' else 85813,
                effective_scene_exposures_full_course=131072 if part=='A' else 343252,
                effective_scene_exposures_selected_prefix=131072 if part=='A' else bank['selected_F_epoch']*85813,
                CPU_parent_process_not_in_rank_CPU_sum=True,inline_evaluation_included=part=='F',
                selected_prefix_wall_and_CPU_not_separately_instrumented=True,rank_cost_records=[ref(p) for p in paths],parameter_source=ref(ROOT/f'analysis/PARAMETERS_{part}_V1.json')))
        bank['cost_limitations']=dict(construction_not_timed_separately=True,feedback_actual_CPU_unknown=True,
            reserved_CPU_not_actual=True,shared_pretraining_and_input_cache_reused_not_free=True,
            stage_wall_sum_not_elapsed_critical_path=True,no_new_deployment_timing=True)
    data.update(status='PASS_S255_ALL_THREE_COMPLETE_WITH_COSTS_AND_TUNE_CURVES',time=stamp(),
        metric_and_cost_version=2,scientific_numeric_source=ref(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V1.json'))
    atomic(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V2.json',data)
    # Preserve the already accepted S254 delivery/report before updating our two owned sections.
    report=B16.parent/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
    backup=ROOT/'provenance/REPORT_BEFORE_S255_FINAL.html'
    if not backup.exists(): shutil.copy2(report,backup)
    old_qa=B16/'stage2_k32_frozen_native_scorer_v1/acceptance/REPORT_ACCEPTANCE.json'
    if not (ROOT/'provenance/S254_REPORT_ACCEPTANCE_BEFORE_S255.json').exists(): shutil.copy2(old_qa,ROOT/'provenance/S254_REPORT_ACCEPTANCE_BEFORE_S255.json')
    producer=B16/'stage2_k32_frozen_native_scorer_v1/code/report_additions_v2.py'
    subprocess.run([sys.executable,'-u','-B',str(producer)],check=True)
    subprocess.run([sys.executable,'-u','-B',str(producer.parent/'validate_report.py')],check=True)
    import re
    section=re.search(r'<!-- B16_S255 BEGIN -->(.*?)<!-- B16_S255 END -->',report.read_text(),re.S).group(1)
    for bank in data['models']:
        assert str(bank['construction_seed']) in section
        for pop in ['TRAIN','TUNE','TEST']:
            for value in [bank['metrics'][pop]['ePDMS'],bank['metrics'][pop]['Oracle']['Oracle_ePDMS']]: assert f'{value:.4f}' in section
    for key in ['TEST_construction_mean','TEST_construction_sample_SD']: assert f'{data[key]:.4f}' in section
    assert '最低' in section and '构库随机性' in section and 'CPU预留' in section
    atomic(ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V2.json',dict(status='PASS_B16_S255_NUMERICS_COSTS_REPORT_AND_PREVIOUS_CONTENT',time=stamp(),
        models=3,all_TRAIN_TUNE_TEST_complete=True,all_required_TUNE_checkpoints=True,all_three_banks_retained=True,
        analysis=ref(ROOT/'analysis/FULL_RESULTS_AND_COSTS_V2.json'),report=ref(report),before_final_report=ref(backup),
        no_change_to_submitted_scientific_code=True,no_nodes_released=True))
    print('S255_FINAL_NUMERIC_COST_AND_REPORT_ACCEPTANCE',flush=True)


if __name__=='__main__': main()
