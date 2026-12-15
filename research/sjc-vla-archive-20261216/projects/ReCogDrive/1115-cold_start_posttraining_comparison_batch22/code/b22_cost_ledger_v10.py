"""Queue start/end device time, separated from utilization/fill and search."""
from b22_common_v1 import *
import collections
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def role(ident,task=None):
    args=(task or {}).get('argv',[])
    if 'signal_summary' in ident:return 'RL_signal_analysis'
    if any(v in ident for v in ['rolling_recovery','recovery_restart','policy_reference_signal','CPU_score_w8_w13','shared_CPU_anchors_native32']):return 'engineering'
    if any(v in ident for v in ['real16','actual16','native_accept']):return 'engineering'
    if '--trial' in args:
        trial=args[args.index('--trial')+1]
        scope=args[args.index('--scope')+1] if '--scope' in args else ''
        if trial.startswith(('RECOVERY','DSW')) or scope.startswith('DSW'):return 'engineering'
        if trial.startswith('LR'):return 'LR_search'
    if '_CPU_score_' in ident:return 'LR_search'
    if any(x in ident for x in ['LR1_pilot','LR2_pilot','LR3_pilot','six_LR_panel','_CPU_score_v3']):return 'LR_search'
    if any(x in ident for x in ['real16','actual16','native_accept','CPU_score_w8_w13']):return 'engineering'
    if any(x in ident for x in ['independent_cold_formal','cold_formal_accept','hard_mining']):return 'necessary_preparation'
    if 'formal_train' in ident:return 'formal_training'
    if 'TUNE' in ident:return 'formal_validation'
    if any(x in ident for x in ['TEST','TRAIN_terminal']):return 'terminal_evaluation'
    return 'classification_pending_explicit_review'

def main():
    rows=[];totals=collections.defaultdict(lambda:collections.defaultdict(float))
    for source in sorted((ROOT/'resources/submissions').glob('*.json')):
        ident=source.stem;path=POOL/'tasks'/(ident+'.json');
        if not path.exists():
            record=next(v for v in read(ROOT/'resources/SUPERSEDED_TASKS_V6.json')['records'] if v['old']==ident)
            path=Path(record['archive']['path'])
        task=read(path)
        started=POOL/'claims'/ident/'STARTED.json';ended=POOL/'results'/(ident+'.json')
        if not started.exists() or not ended.exists():continue
        begin=read(started);end=read(ended);seconds=(datetime.datetime.fromisoformat(end['time'])-datetime.datetime.fromisoformat(begin['time'])).total_seconds()
        assert seconds>=0
        allocation=begin['allocation'];GPU=len(allocation['devices']);CPU=len(allocation['cpu_ids'])
        argv=task['argv'];group=argv[argv.index('--group')+1] if '--group' in argv else 'SHARED_ENGINEERING'
        entry=dict(task=ident,group=group,phase=role(ident,task),status=end['status'],started=begin['time'],ended=end['time'],
            node=end['node'],allocated_GPUs=GPU,allocated_wall_seconds=seconds,GPU_hours=GPU*seconds/3600,
            reserved_CPU_hours=CPU*seconds/3600,reserved_CPU_is_not_actual_consumption=True,
            source_start=ref(started),source_end=ref(ended),utilization_never_discounts_device_time=True,
            public_idle_fill_is_not_scientific_compute=True)
        rows.append(entry);totals[group][entry['phase']]+=entry['GPU_hours']
    save(ROOT/'costs/CURRENT_LEDGER_V10.json',dict(status='PARTIAL_ACTUAL_COMPLETED_TASK_LEDGER_NOT_FINAL_ACCEPTANCE',time=stamp(),
         rows=rows,completed_GPU_hours_by_group_and_phase={g:dict(v) for g,v in totals.items()},
         ongoing_tasks_not_zero_cost_their_final_cost_pending=True,
         necessary_cold_build_plus_formal_TUNE_budget_GPUh=199.9400766488888,
         LR_search_and_engineering_separate_consistent_with_G1_boundary=True,
         native32_shared_anchor_probe_classified_by_engineering_purpose_not_its_LR_input_config=True,
         final_total_must_add_search_engineering_failures_and_terminal_evaluation=True,
         CPU_actual_sources='scientific receipts; current reserved CPU hours are not CPU consumed',
         DSW_engineering_costs_and_FLOPs_will_be_joined_with_explicit_coverage_limits=True),replace=True)
    print('B22_ACTUAL_COMPLETED_TASK_COST_LEDGER',len(rows),flush=True)

if __name__=='__main__':main()
