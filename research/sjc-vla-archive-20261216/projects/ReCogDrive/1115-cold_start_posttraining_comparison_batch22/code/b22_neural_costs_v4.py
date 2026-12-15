"""Compute production arithmetic from measured graph probes and actual calls, not device peaks."""
from b22_common_v1 import *
import collections

def raw_cost(group,scope='formal'):
    probe=read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')
    assert probe['status']=='PASS_B22_RAW_PREFIX_AND_G5_ARITHMETIC_COVERAGE'
    prefix=probe['frozen_prefix']['covered_FLOPs_including_estimates'];g5=probe['one_native_G5_trajectory']['covered_FLOPs_including_estimates']
    source=ROOT/'cold_start'/group/scope/'COMPLETE.json'
    if not source.exists():return None
    receipt=read(source);calls=base=0;cpu=0.;peak=0.;bytes_=0;refs=[]
    for p in receipt['rank_receipts']:
        r=read(p);records=r['raw_case_records'];assert all(v['pixel_shape']==probe['pixel_shape'] for v in records)
        assert len(records)==r['scenes'];calls+=len(records);base+=r.get('Base_S0_calls',0);cpu+=r['CPU_seconds']
        peak=max(peak,r['peak_GPU_allocated_GiB']);bytes_+=r.get('cache_bytes',0);refs.append(ref(p))
    if group.endswith('NAT'):assert base==0
    return dict(status='MEASURED_NEURAL_COLD_PREPARATION_ARITHMETIC',group=group,scope=scope,raw_prefix_calls=calls,
        original_Base_G5_calls=base,PFLOPs=(calls*prefix+base*g5)/1e15,
        CPU_body_seconds=cpu,CPU_import_and_startup_not_fully_covered=True,peak_single_GPU_allocated_GiB=peak,cache_bytes=bytes_,
        sources=refs,arithmetic_probe=ref(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json'),
        no_training_hard_mining_for_NAT=group.endswith('NAT'))

def main():
    g5=read(ROOT/'acceptance/RAW_PREFIX_AND_NATIVE_EVAL_FLOPS_DSW_V1.json')['one_native_G5_trajectory']['covered_FLOPs_including_estimates']
    routes=[]
    for group in GROUPS:
        row=dict(group=group,cold_preparation=raw_cost(group),completed_prediction_costs=[],training_checkpoint_costs=[])
        for path in (ROOT/'evaluation'/group).glob('*/COMPLETE.json'):
            d=read(path)
            if d.get('status')!='COMPLETE_B22_NATIVE_POLICY_PREDICTIONS':continue
            count=d['scenes']*d['noises'];rank=[read(p) for p in d['rank_receipts']]
            assert sum(r['scenes'] for r in rank)==d['scenes']
            phase='engineering' if 'REAL16' in d['name'] or d['name'].startswith('DSW') else 'LR_search' if d['name'].endswith('PANEL') else 'terminal' if d['name'].startswith('FINAL') else 'formal_validation'
            row['completed_prediction_costs'].append(dict(phase=phase,name=d['name'],scenes=d['scenes'],original_G5_calls=count,PFLOPs=count*g5/1e15,
                source=ref(path),CPU_rank_seconds=sum(r['CPU_seconds'] for r in rank),peak_single_GPU_allocated_GiB=max(r['peak_allocated_GiB'] for r in rank),
                CPU_launcher_and_imports_not_fully_covered=True))
        for path in (ROOT/'runs'/group).glob('*/*/checkpoints/*.json'):
            d=read(path)
            if d.get('status')!='COMPLETE_B22_FULL_RECOVERY_CHECKPOINT':continue
            # Each value is cumulative, including resumed prefixes. Never sum
            # all checkpoints or repeated continuation segments as disjoint work.
            trial,scope=path.relative_to(ROOT/'runs'/group).parts[:2]
            phase='engineering' if trial.startswith(('RECOVERY','DSW')) or scope.startswith('DSW') or scope in ['real16','shared_engineering_v1'] else 'LR_search' if trial.startswith('LR') else 'formal_training'
            if phase!='engineering':assert 'cumulative_training_FLOPs' in d,path
            row['training_checkpoint_costs'].append(dict(phase=phase,path=str(path),update=d['completed_updates'],world=d['world'],
                cumulative_PFLOPs=d['cumulative_training_FLOPs']['total_FLOPs']/1e15 if 'cumulative_training_FLOPs' in d else None,
                source=ref(path),cumulative_not_additive_across_checkpoints=True))
        routes.append(row)
    save(ROOT/'costs/NEURAL_ARITHMETIC_CURRENT_V4.json',dict(status='PARTIAL_MEASURED_PRODUCTION_NEURAL_FLOPS_LEDGER',time=stamp(),routes=routes,
        MAC_equals_two_FLOPs=True,RNG_communication_CPU_geometry_and_IO_excluded_from_neural_FLOPs=True,
        CPU_official_simulation_must_be_reported_separately=True,engineering_separate_not_hidden_as_production=True,
        completed_only_not_final_sufficiency_or_delivery=True),replace=True)
    print('B22_PRODUCTION_NEURAL_COSTS_UPDATED',len(routes),flush=True)

if __name__=='__main__':main()
