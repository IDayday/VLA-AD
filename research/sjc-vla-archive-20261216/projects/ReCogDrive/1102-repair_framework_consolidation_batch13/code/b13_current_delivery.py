"""Current user scope, separate from the superseded ALL12/K8-main closeout.

Read accepted scientific receipts and current reporting identities.  This module
never submits tasks, changes models, or treats a queue exit as scientific proof.
Report reconstruction is a later, explicitly gated operation.
"""
from b13_common import *
import argparse

INVENTORY = ROOT/'resources/COMPUTE_COMPLETION_INVENTORY_20261104_1747.json'
IL1 = ROOT/'stage4_il_v1_clean/workflow'
HG = W/'1104-hugsim_core_workflow_evaluation'


def checked(path, status=None):
    value = read(path)
    assert value['status'] == status if status else value['status'].startswith(('PASS_', 'FROZEN_')), (path, value.get('status'))
    return value


def check_ref(value):
    assert Path(value['path']).is_file(), value['path']
    assert sha(value['path']) == value['sha256'], value['path']
    return read(value['path'])


def inspect(strict=False):
    original = read(INVENTORY)
    rows = []
    # Keep the original completed-science ledger immutable, including report
    # hashes that referred to the deleted documentation directory.
    for item in original['rows']:
        if 'science_receipt' not in item:
            continue
        value = check_ref(item['science_receipt'])
        assert value['status'] == item['status']
        rows.append(dict(requirement=item['requirement'], source=item['science_receipt'],
                         status=value['status']))
    requirements = [
        ('formal_core_logical_training_cost', ROOT/'stage7_deployment/OFFLINE_LOGICAL_COST_LEDGER.json', 'AUDITED_B13_CORE_LOGICAL_COST_AND_REUSE_BOUNDARIES'),
        ('clean_IL_PDMS_pairs', ROOT/'stage4_il_v1_clean/pairs/FINAL_ACCEPTANCE.json', 'PASS_B13_CLEAN_IL_PDMS_PAIRING_FULL_WORKFLOW'),
        ('clean_IL_all_K_full_repeats', IL1/'USER_GRID_FINAL_ACCEPTANCE.json', 'PASS_B13_USER_IL_V1_FINAL_GRID'),
        ('clean_IL_reporting_roles', IL1/'REPORTING_ROLES_ACCEPTANCE.json', 'PASS_B13_USER_IL_V1_SELECTED_REPORTING_ROLES'),
        ('clean_IL_large_K_full_repeats', ROOT/'stage8_multi_experts/IL_v1/run_v1/workflow/FINAL_ACCEPTANCE.json', 'PASS_B13_MULTIK_TWO_K_COMPLETE_REPEATED_WORKFLOWS'),
        ('clean_IL_highest_large_K_raw_cost', ROOT/'stage8_multi_experts/IL_v1/deployment_highest_v3/ACCEPTANCE.json', 'PASS_B13_HIGHEST_MULTIK_RAW_COST'),
    ]
    pending = []
    for label, path, status in requirements:
        if not path.exists():
            pending.append(dict(requirement=label, path=str(path)))
            continue
        value = checked(path, status)
        rows.append(dict(requirement=label, source=ref(path), status=value['status']))
    rolepath = ROOT/'resources/CURRENT_IL_V2_REPORTING_SELECTION.json'
    roles = checked(rolepath, 'FROZEN_B13_VALIDATION_SELECTED_IL_V2_K10_PRIMARY')
    assert roles['K'] == 10 and roles['dose'] == 1.5
    assert roles['representative_seed'] == 20261028 and roles['representative_epoch'] == 4
    assert roles['selection_uses_TEST'] is False and roles['HUGSIM_main_complete'] is True
    main = check_ref(roles['source_configuration_and_three_seed_statistics'])
    assert main['K'] == 10 and main['dose'] == 1.5 and main['uses_TEST'] is False
    assert main['statistics'] == roles['statistics']
    hard = check_ref(roles['two_stage'])
    assert abs(hard['ePDMS'] - 38.8995106899) < 1e-8
    hgptr = checked(HG/'resources/FINAL_IL_K10_TUNE_REPRESENTATIVE.json', 'PASS_HUGSIM_IL_V2_MAIN_K10_TUNE_REPRESENTATIVE')
    hg = check_ref(hgptr['source'])
    assert hg['status'] == 'PASS_HUGSIM_IL_V2_VALIDATION_MAIN_K10_SEED28'
    conditional = None
    gridpath = IL1/'USER_GRID_FINAL_ACCEPTANCE.json'
    if gridpath.exists():
        grid = checked(gridpath, 'PASS_B13_USER_IL_V1_FINAL_GRID')
        models = grid['models']
        assert len(models) == 13 and sorted({m['K'] for m in models}) == [8, 16, 32]
        assert grid['direct_baseline_is_own_declared_workflow'] and not grid['uses_E1_as_baseline']
        assert grid['ablation_trigger_strictly_above_92'] == (grid['best_TEST'] > 92.)
        path = ROOT/'stage9_il_pdms_ablations'/('FINAL_ACCEPTANCE.json' if grid['best_TEST'] > 92. else 'CONDITIONAL_CLOSEOUT.json')
        if path.exists():
            conditional = checked(path, 'PASS_B13_IL_V1_FROZEN_K_COMPLETE_ABLATION_PACKAGE' if grid['best_TEST'] > 92. else 'PASS_B13_IL_V1_E2E_ABLATIONS_NOT_TRIGGERED')
            if grid['best_TEST'] > 92.:
                assert conditional['baseline_is_frozen_formal_IL_workflow'] is True
                assert conditional['uses_new_E1_baseline'] is False
            else:
                assert conditional['best_TEST'] == grid['best_TEST']
            rows.append(dict(requirement='conditional_IL_E2E_resolution', source=ref(path), status=conditional['status']))
        else:
            pending.append(dict(requirement='conditional_IL_E2E_resolution', path=str(path)))
    else:
        pending.append(dict(requirement='conditional_IL_E2E_resolution', waiting_for=str(gridpath)))
    if strict:
        assert not pending, pending
    return dict(status='PASS_B13_CURRENT_COMPUTE_SCOPE_COMPLETE' if not pending else 'PENDING_B13_CURRENT_COMPUTE_SCOPE',
        time=stamp(),accepted_scientific_receipts=rows,pending=pending,
        IL_v2_final_reporting_roles=ref(rolepath),IL_v2_main_K=10,IL_v2_main_seed=20261028,
        IL_v2_two_stage=roles['two_stage'],HUGSIM_main=ref(HG/'resources/FINAL_IL_K10_TUNE_REPRESENTATIVE.json'),
        original_RL_core_unchanged=True,old_E1_is_not_core=True,
        report_reconstruction_is_separate=True,does_not_claim_goal_complete=True,
        current_scope_overrides_legacy_b13_closeout=True)


def preparation_cost():
    """Charge unused speculative A work; never turn it into extra TEST models."""
    base=ROOT/'stage8_multi_experts/IL_v1/run_v1';wf=base/'workflow'
    manifest=read(wf/'A_PRECOMPUTE_RESERVATIONS_K32.json')
    choice=read(wf/'EARLY_K32_REPEAT_SELECTION.json');rows=[]
    for item in manifest['models']:
        cfg=check_ref(item['config']);selected=item['dose']==choice['dose'];tasks=[]
        for operation in ['A','prediction']:
            alternatives=[item[operation+'_task'],f'b13_r113_early_K32_S{item["seed"]}_selected_{operation}']
            results=[read(POOL/'results'/f'{ident}.json') for ident in alternatives if (POOL/'results'/f'{ident}.json').exists()]
            assert len(results)==1 and results[0]['status']=='COMPLETE', (alternatives,results)
            result=results[0];ident=result['task'];task=read(POOL/'tasks'/f'{ident}.json')
            assert task['arguments'][task['arguments'].index('--config')+1]==item['config']['path']
            start=read(POOL/'claims'/ident/'STARTED.json')['time']
            wall=(datetime.datetime.fromisoformat(result['time'])-datetime.datetime.fromisoformat(start)).total_seconds()
            assert wall>0 and task['resources']['gpu_count']==16
            tasks.append(dict(operation=operation,task=ident,wall_seconds=wall,allocated_GPU_hours=wall*16/3600,
                result=ref(POOL/'results'/f'{ident}.json')))
        for epoch in range(1,5):
            receipt=checked(wf/'runs'/cfg['name']/f'formal/epoch{epoch}/COMPLETE.json','COMPLETE_B13_CORE_EPOCH')
            assert receipt['exposed']==32768 and receipt['calls']==3 and not receipt['engineering_only']
        prediction=checked(wf/'predictions'/cfg['name']/'formal/COMPLETE.json','COMPLETE_B13_V1_PREDICTIONS')
        assert prediction['scenes']==115434
        has_scorer=(wf/'scorers'/cfg['name']/'formal/COMPLETE.json').exists()
        assert has_scorer==selected, (cfg['name'],selected,has_scorer)
        rows.append(dict(dose=item['dose'],seed=item['seed'],selected_for_scoring=selected,
            config=item['config'],tasks=tasks,teacher_exposures=4*32768,
            predicted_scene_candidate_pairs=115434*33,extra_TEST_candidate=False))
    assert len(rows)==4 and sum(not r['selected_for_scoring'] for r in rows)==2
    unused=[r for r in rows if not r['selected_for_scoring']]
    result=dict(status='PASS_DECLARED_K32_A_PREPARATION_ACTUAL_EXTRA_COST_LEDGER',time=stamp(),rows=rows,
        source=ref(wf/'A_PRECOMPUTE_RESERVATIONS_K32.json'),choice=ref(wf/'EARLY_K32_REPEAT_SELECTION.json'),
        unselected_A_models=2,unselected_extra_teacher_exposures=sum(r['teacher_exposures'] for r in unused),
        unselected_extra_predicted_scene_candidate_pairs=sum(r['predicted_scene_candidate_pairs'] for r in unused),
        unselected_extra_allocated_GPU_hours=sum(t['allocated_GPU_hours'] for r in unused for t in r['tasks']),
        GPU_hours_are_reserved_job_wall_time_not_measured_hardware_utilization=True,
        scientific_ordinary_models_still13=True,no_unselected_FH_or_TEST_selection=True)
    path=ROOT/'resources/K32_A_PREPARATION_EXTRA_COST_FINAL.json'
    atomic(path,result,True);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--strict',action='store_true');parser.add_argument('--save',action='store_true');parser.add_argument('--preparation-cost',action='store_true')
    args=parser.parse_args()
    if args.preparation_cost:
        result=preparation_cost();print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2));return
    result=inspect(args.strict)
    if args.save:
        atomic(ROOT/'resources/CURRENT_COMPUTE_SCOPE_AUDIT.json',result)
    print(json.dumps(dict(status=result['status'],receipts=len(result['accepted_scientific_receipts']),
        pending=result['pending'],IL_v2_final=dict(K=result['IL_v2_main_K'],seed=result['IL_v2_main_seed'])),ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':main()
