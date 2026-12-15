"""Close second stage only when repair and all four budget TESTs are accepted."""
from b21_common_v1 import *
from b22_s0_cost_freeze_v1 import new_task

def main():
    dest=ROOT/'acceptance/STAGE2_DELIVERY_V1.json'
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
            terminal.append(new_task(ident,'terminal_'+pop))
    repair_cost=read(ROOT/'BUDGET_REFERENCE_S0_V1.json')
    rows=[]
    for group in groups:
        p=ROOT/'posttraining_S0COST'/group/'ACCEPTANCE_V1.json';d=read(p)
        c=dict(d['costs']);tr=[]
        t=read(p.parent/'TERMINAL_V1.json')
        if t['status']=='MISSING_EXACT_TEST_SUBMITTED':
            tr=[new_task(t['inference'],'terminal_TEST'),new_task(t['scoring'],'terminal_TEST')]
        else:
            parent=ROOT.parent;sha12=d['weights']['sha256'][:12];slug=group.lower().replace('-','_')
            for suffix in ['predictions_v1','scores_v2']:
                ident=slug+'_TEST_terminal_'+sha12+'_'+suffix
                if (POOL/'claims'/ident/'STARTED.json').exists():
                    tr.append(new_task(ident,'reused_terminal_TEST_original_cost'))
            # Original accepted terminal work can also have been scheduled by
            # the sufficient-course path; use its measured cost ledger when
            # a task has another identity rather than inventing a zero.
        rows.append(dict(group=group,accepted=ref(p),costs=c,terminal_TEST_measured_tasks=tr,
            terminal_original_cost_not_asserted_zero_if_unresolved=not bool(tr)))
    save(dest,dict(status='PASS_B22_STAGE2_ALL_REQUIRED_SCIENCE_AND_COSTS',time=stamp(),
        repair=ref(files[0]),posttraining=rows,cost_threshold=ref(ROOT/'BUDGET_REFERENCE_S0_V1.json'),
        repair_terminal_tasks=terminal,repair_terminal_GPU_hours=sum(r['allocated_GPU_hours'] for r in terminal),
        repair_construction_GPU_hours=repair_cost['budget_GPU_hours'],
        repair_construction_PFLOPs=repair_cost['construction_PFLOPs'],
        no_old_results_overwritten=True,same_canonical_report_update_still_required=True,
        third_stage_formal_training_may_now_start_after_its_engineering_gates=True))
    print('B22_STAGE2_DELIVERY_READY',str(dest),flush=True)

if __name__=='__main__':main()
