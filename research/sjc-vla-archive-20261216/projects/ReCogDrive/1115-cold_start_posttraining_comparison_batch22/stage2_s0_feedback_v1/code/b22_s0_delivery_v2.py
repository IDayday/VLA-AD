"""Close second stage only when repair and all four budget TESTs are accepted."""
from b21_common_v1 import *
from b22_s0_cost_freeze_v1 import new_task

def terminal_task(ident,kind):
    return dict(new_task(ident,kind),classification='final_evaluation')

def main():
    dest=ROOT/'acceptance/STAGE2_DELIVERY_V2.json'
    if dest.exists():return
    groups=['B22-SFT-NAT','B22-SFT-BAL','B22-GRPO-NAT','B22-GRPO-BAL']
    files=[ROOT/'acceptance/REPAIR_S0_FULL_MODEL_V1.json']+[ROOT/'posttraining_S0COST'/g/'ACCEPTANCE_V1.json' for g in groups]
    if not all(p.exists() for p in files):return
    import numpy as np
    cfg=read(ROOT/'configs/REPAIR_S0_V1.json');wf=Path(cfg['workflow_root']);f=read(wf/'F_FROZEN_SELECTION.json')
    assert sha(f['weights']['path'])==f['weights']['sha256']
    a=read(wf/'A_READY_V1.json')
    merged=read(ROOT/'REPAIR_S0/feedback/merged_v1/COMPLETE.json')
    assert merged['scenes']==85813 and merged['candidates']==33 and merged['noises']==1 and merged['teacher_count']==32768
    terminal=[]
    for pop in ['TRAIN','TEST']:
        graph=read(ROOT/'resources'/('FINAL_'+pop+'_GRAPH_V1.json'))
        for ident in graph['tasks']:
            if 'actual16' in ident:continue
            terminal.append(terminal_task(ident,'terminal_'+pop))
    repair_cost=read(ROOT/'BUDGET_REFERENCE_S0_V1.json')
    rows=[]
    for group in groups:
        p=ROOT/'posttraining_S0COST'/group/'ACCEPTANCE_V1.json';d=read(p)
        c=dict(d['costs']);tr=[]
        t=read(p.parent/'TERMINAL_V1.json')
        if t['status']=='MISSING_EXACT_TEST_SUBMITTED':
            tr=[terminal_task(t['inference'],'terminal_TEST'),terminal_task(t['scoring'],'terminal_TEST')]
        else:
            parent=ROOT.parent;sha12=d['weights']['sha256'][:12];slug=group.lower().replace('-','_')
            for suffix in ['predictions_v1','scores_v2']:
                ident=slug+'_TEST_terminal_'+sha12+'_'+suffix
                if (POOL/'claims'/ident/'STARTED.json').exists():
                    tr.append(terminal_task(ident,'reused_terminal_TEST_original_cost'))
            # Original accepted terminal work can also have been scheduled by
            # the sufficient-course path; use its measured cost ledger when
            # a task has another identity rather than inventing a zero.
        prefix_id=group.lower().replace('-','_')+'_TEST_raw_conditions_v2'
        assert (POOL/'results'/(prefix_id+'.json')).exists()
        tr.append(terminal_task(prefix_id,'reused_terminal_TEST_raw_prefix_original_cost'))
        rows.append(dict(group=group,accepted=ref(p),costs=c,terminal_TEST_measured_tasks=tr,
            terminal_original_cost_not_asserted_zero_if_unresolved=not bool(tr)))
    oldflops=read(W/'1113-minimal_repair_workflow_cost_batch21/flops/PER_STAGE_FLOPS.json')['rows']
    def factor(name):
        r=next(v for v in oldflops if v['stage']==name and v['group'] in ['SHARED','G1_FULL_REFERENCE'])
        return (r['registered_matrix_attention_FLOPs']+r['estimated_scalar_FLOPs'])/r['actual_multiplier']
    raw_TEST=sum(factor('P0_'+k)*12146 for k in ['ReCogDrive_visual_and_VLM','interface_projection','DrivoR_front_visual','DrivoR_frozen_ego'])
    A_TEST=factor('P5_own_A_inference')*(12146/2)
    F_terminal=factor('P6_joint_F_TUNE_all_epochs')*((85813+12146)/4)
    G_calls=sum(read(wf/'selected_G_policy'/pop/'formal/COMPLETE.json')['cost']['original_G5_calls'] for pop in ['TRAIN','TEST'])
    G_terminal=factor('P3_TRAIN_G5_completed_shards')*G_calls
    terminalPF=(raw_TEST+A_TEST+F_terminal+G_terminal)/1e15
    save(dest,dict(status='PASS_B22_STAGE2_ALL_REQUIRED_SCIENCE_AND_COSTS',time=stamp(),
        repair=ref(files[0]),posttraining=rows,cost_threshold=ref(ROOT/'BUDGET_REFERENCE_S0_V1.json'),
        repair_terminal_tasks=terminal,repair_terminal_GPU_hours=sum(r['allocated_GPU_hours'] for r in terminal),
        repair_terminal_PFLOPs=terminalPF,repair_terminal_actual_G5_calls=G_calls,
        repair_terminal_FLOPs_definition='same registered graph factors times actual final raw image, auxiliary summary, joint F and cached G5 calls; CPU geometry/IO/RNG/communication excluded',
        repair_full_build_and_terminal_GPU_hours=repair_cost['budget_GPU_hours']+sum(r['allocated_GPU_hours'] for r in terminal),
        repair_full_build_and_terminal_PFLOPs=repair_cost['construction_PFLOPs']+terminalPF,
        repair_construction_GPU_hours=repair_cost['budget_GPU_hours'],
        repair_construction_PFLOPs=repair_cost['construction_PFLOPs'],
        no_old_results_overwritten=True,same_canonical_report_update_still_required=True,
        third_stage_formal_training_may_now_start_after_its_engineering_gates=True))
    print('B22_STAGE2_DELIVERY_READY',str(dest),flush=True)

if __name__=='__main__':main()
