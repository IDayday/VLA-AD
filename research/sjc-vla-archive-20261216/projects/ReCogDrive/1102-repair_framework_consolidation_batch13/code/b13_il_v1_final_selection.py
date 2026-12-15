"""Freeze clean IL/PDMS reporting roles after all K8/16/32 repetitions.

Validation-selected repeated results and user-requested highest TEST observations
are separate records. No training, scores or existing historical result changes.
"""
from b13_common import *
import argparse

BASE=ROOT/'stage4_il_v1_clean'
WF=BASE/'workflow'
LARGE=ROOT/'stage8_multi_experts/IL_v1/run_v1'


def main():
    check_code();import numpy as np
    gridpath=WF/'USER_GRID_FINAL_ACCEPTANCE.json';grid=read(gridpath)
    assert grid['status']=='PASS_B13_USER_IL_V1_FINAL_GRID'
    small=read(WF/'K8_FINAL_ACCEPTANCE_USER_V1.json');large=read(LARGE/'workflow/FINAL_ACCEPTANCE.json')
    groups=[dict(K=8,dose=small['dose'],models=small['models'])]
    groups += [dict(K=g['K'],dose=g['dose'],models=g['models']) for g in large['groups']]
    assert sorted(g['K'] for g in groups)==[8,16,32]
    for group in groups:
        assert sorted(m['seed'] for m in group['models'])==[20261026,20261027,20261028]
        statistics={}
        for population in ['TRAIN','TUNE','TEST']:
            rows=[next(row for row in model['rows'] if row['main'] and row['population']==population) for model in group['models']]
            values=np.array([row['PDMS'] for row in rows]);base=rows[0]['Base_PDMS'];oracle=rows[0]['Oracle_PDMS']
            assert all(row['Base_PDMS']==base and row['Oracle_PDMS']==oracle for row in rows)
            statistics[population]=dict(mean=float(values.mean()),training_seed_SD=float(values.std(ddof=1)),
                values=values.tolist(),Base_PDMS=base,delta=float(values.mean()-base),Oracle_PDMS=oracle)
        group['statistics']=statistics
    chosen=max(groups,key=lambda g:(g['statistics']['TUNE']['mean'],-g['K'],-g['dose']))
    representative=max(chosen['models'],key=lambda m:(m['TUNE_PDMS'],-m['seed']))
    for model in grid['models']:
        for source in [model['config'],*[row['source'] for row in model['rows']]]:
            assert sha(source['path'])==source['sha256'],source['path']
    def test(model):return next(row['PDMS'] for row in model['rows'] if row['main'] and row['population']=='TEST')
    best=max(grid['models'],key=lambda m:(test(m),-m['K'],-m['dose'],-m['seed']))
    assert test(best)==grid['best_TEST']
    eligible=[m for m in grid['models'] if test(best)-test(m)<=.05 and (test(best)<=92. or test(m)>92.)]
    simple=min(eligible,key=lambda m:(m['K'],-test(m),m['dose']))
    selection=dict(status='FROZEN_B13_IL_V1_MAIN_BY_REPEATED_TUNE',time=stamp(),K=chosen['K'],dose=chosen['dose'],
        representative=representative['config'],representative_model=representative,statistics=chosen['statistics'],
        groups=groups,uses_TEST=False,criterion='dose within each K and final K by complete TUNE; representative seed by TUNE',
        source_grid=ref(gridpath),source_clean_pairs=ref(BASE/'expert_fitting/PAIRS.json'))
    atomic(WF/'MAIN_SELECTION.json',selection,True)
    atomic(WF/'USER_COMPETITOR_SELECTION.json',dict(status='FROZEN_B13_IL_V1_USER_TEST_OBSERVATION_COMPETITOR',time=stamp(),
        selected=simple,highest_observation=best,highest_TEST=test(best),selected_TEST=test(simple),uses_TEST=True,
        rule='Within0.05 of highest observed TEST; prefer fewer experts; if best>92 require chosen>92 too',
        endpoint_ablation_trigger_strictly_above92=test(best)>92.,
        potential_core_competitor=test(simple)>92.,potentially_exceeds_RL_formal_mean=test(simple)>92.4073918466,
        RL_formal_three_seed_mean=92.4073918466,point_vs_mean_comparison_is_not_stability_proof=True,
        historical_RL_main_unchanged=True,source_grid=ref(gridpath),TUNE_selection=ref(WF/'MAIN_SELECTION.json')),True)
    atomic(WF/'REPORTING_ROLES_ACCEPTANCE.json',dict(status='PASS_B13_USER_IL_V1_SELECTED_REPORTING_ROLES',time=stamp(),
        TUNE_main=ref(WF/'MAIN_SELECTION.json'),user_observed_competitor=ref(WF/'USER_COMPETITOR_SELECTION.json'),
        all_three_K_repeated=True,ordinary_input=True,no_Oracle_or_training_replay_substituted_for_TEST=True),True)
    print('IL_V1_REPORTING_ROLES_FROZEN','TUNE_K',chosen['K'],'TUNE_dose',chosen['dose'],
        'three_seed_TEST',chosen['statistics']['TEST']['mean'],'best_TEST',test(best),'E2E_GATE',test(best)>92.,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args();main()
