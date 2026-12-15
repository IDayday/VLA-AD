"""User's conditional IL/PDMS follow-up; never train or select epochs with TEST."""
from b13_common import *
BASE=ROOT/'stage4_il_v1_clean'

def gate():
    check_code()
    pairs=read(BASE/'expert_fitting/PAIRS.json');assert pairs['all_qualified_actual_v1_PDMS'] and pairs['no_RL_states'] and pairs['no_IL_v2_qualified_states']
    full=read(BASE/'workflow/FINAL_ACCEPTANCE.json');assert full['status']=='PASS_B13_IL_V1_FULL_REPEATED_TRANSFER'
    first=read(BASE/'workflow/FIRST_SEED_ACCEPTANCE.json');models={m['config']['path']:m for m in first['models']}
    for g in full['groups']:
        for m in g['models']:models[m['config']['path']]=m
    observations=[]
    for m in models.values():
        row=next(r for r in m['rows'] if r['main'] and r['population']=='TEST')
        observations.append(dict(K=m['K'],dose=m['dose'],seed=m['seed'],epoch=m['epoch'],PDMS=row['PDMS'],source=row['source'],config=m['config']))
    best=max(observations,key=lambda r:r['PDMS']);strength=read(ROOT/'stage2_strength/ACCEPTANCE.json')
    reference=next(r['PDMS_mean'] for r in strength['summary'] if r['dose']=='L15' and r['population']=='TEST')
    value=dict(status='DECIDED_B13_CLEAN_IL_V1_COMPETITOR_GATE',time=stamp(),qualified_92=best['PDMS']>=92.,clean_pairs_verified=True,best_TUNE_selected_TEST_observation=best,all_observations=observations,main_by_TUNE=ref(BASE/'workflow/MAIN_SELECTION.json'),RL_formal_three_seed_TEST_reference=reference,best_observation_exceeds_RL_mean=best['PDMS']>reference,comparison_uses_different_summary_statistics=True,not_automatically_replacing_RL_main=True,threshold_used_for_followup_not_epoch_selection=True,source=ref(BASE/'workflow/FINAL_ACCEPTANCE.json'),next_action='BUILD_IL_V1_K16_K32_THEN_FREEZE_K_BEFORE_FULL_ABLATIONS' if best['PDMS']>=92 else 'NO_CONDITIONAL_MULTIK_OR_ABLATIONS',ablation_report='stage9_il_pdms_ablations.html',multi_report='stage8_multi_expert_capacity.html')
    atomic(BASE/'workflow/COMPETITOR_GATE.json',value,True)
    if not value['qualified_92']:
        atomic(ROOT/'resources/CONDITIONAL_IL_V1_CLOSEOUT.json',dict(status='PASS_B13_CONDITIONAL_IL_V1_NOT_TRIGGERED',time=stamp(),gate=ref(BASE/'workflow/COMPETITOR_GATE.json'),no_conditional_computation_required=True),True)
    print('IL_V1_COMPETITOR_FOLLOWUP_DECISION',value['qualified_92'],best['PDMS'],value['next_action'],flush=True)

def dispatch():
    check_code();code=Path(__file__).resolve()
    task=submit('b13_r082_clean_IL_v1_competitor_gate',code,['gate'],cpu=16,needs=[need(BASE/'workflow/FINAL_ACCEPTANCE.json','PASS_B13_IL_V1_FULL_REPEATED_TRANSFER')],priority=70)
    atomic(ROOT/'resources/submissions/r082_clean_IL_v1_competitor.json',dict(time=stamp(),tasks=[task],scope='User92 threshold review; if triggered root must run IL/v1 largeK before separate full ablations'),True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['gate','dispatch']);a=p.parse_args();{'gate':gate,'dispatch':dispatch}[a.action]()
