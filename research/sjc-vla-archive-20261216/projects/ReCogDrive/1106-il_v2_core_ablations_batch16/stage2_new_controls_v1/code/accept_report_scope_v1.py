"""Final delivery scope gate: every new research branch, never a scheduling gate."""
from s215_common_v1 import *

def passed(path):
    d=read(path);assert d['status'].startswith('PASS'),(str(path),d['status'])
    return d

def main():
    evidence=[]
    def keep(path):
        result=passed(path);evidence.append(ref(path));return result
    graph=read(ROOT/'resources/S213_TASK_GRAPH_V1.json');assert len(graph['models'])==3
    random=[]
    for entry in graph['models']:
        cfg=read(entry['config']['path']);assert ref(entry['config']['path'])==entry['config']
        lib=read(entry['library']['path']);assert lib['construction_seed']==entry['construction_seed']
        ordinary=keep(B16/'accepted'/(cfg['name']+'.json'))
        assert set(ordinary['population_metrics'])=={'TRAIN','TUNE','TEST'}
        assert ordinary['Base_and_Oracle_consistent']
        native=keep(ROOT/'S214_native_random'/f'C{lib["construction_seed"]}/ACCEPTANCE.json')
        assert native['all33_candidates_jointly_scored'] and native['S0_choice_fixed_for_S0_S4']
        assert native['native_four_view_zero_adaptation'] and native['official_Nav2_weights_and_coefficients']
        random.append(dict(construction_seed=lib['construction_seed'],ordinary_TEST=ordinary['population_metrics']['TEST']['ePDMS'],
            native_TEST=native['population_metrics']['TEST']['ePDMS']))
    native=keep(ROOT/'S215_native_DrivoR_Nav2/ACCEPTANCE.json')
    assert native['request_to_result_minutes']<=270
    keep(ROOT/'S215_native_DrivoR_Nav2/performance/ACCEPTANCE.json')
    for name in ['S213_FIRST_RANDOM_LATENT','S214_FIRST_RANDOM_NATIVE']:
        d=keep(ROOT/'random_raw_cost_v1'/name/'ACCEPTANCE.json')
        assert d['raw_images_and_vehicle_state_each_request'] and d['five_noise_output_validation']
    for name in ['S216_targeted_build','S217_score_aux']:
        source=read(ROOT/name/'ELIGIBILITY_V2.json');assert source['eligible']>0
        evidence.append(ref(ROOT/name/'ELIGIBILITY_V2.json'))
    pairing=ROOT/'S216_targeted_build/pairing_v1'
    no_failure=pairing/'NO_ELIGIBLE_FAILURES_V1.json'
    no_pair=ROOT/'S216_targeted_build/library_fit_v1/NO_NEW_QUALIFIED_PAIR_V1.json'
    if no_failure.exists():
        assert read(pairing/'formal/CASES.json')['scenes']==0
        evidence.append(ref(no_failure));enterprise_status='No legal current-IL failures; no new library'
    elif no_pair.exists():
        pairs=keep(pairing/'FULL_ACCEPTANCE_V1.json');assert pairs['qualified']==0
        evidence.append(ref(no_pair));enterprise_status='Bounded optimization produced no qualified new pairs'
    else:
        d=keep(ROOT/'S216_targeted_build/ACCEPTANCE_V1.json')
        assert d['no_synthetic_A3_or_F_training'] and d['same_real_exposure_and_optimizer_steps']
        assert d['real_pairs']==2386 and d['synthetic_pairs']>0 and d['no_new_physical_D0']
        enterprise_status='Full own real feedback and matched A3/F accepted'
    extra=keep(ROOT/'S217_score_aux/ACCEPTANCE_V1.json')
    assert extra['main_exposure_per_epoch']==85813 and extra['optimizer_steps']==5364
    assert extra['no_extra_ranking'] and extra['no_online_synthetic_input_or_branch']
    assert extra['only_extra_component_BCE'] and {r['kind'] for r in extra['rows']}=={'REAL_EXTRA','SYN_EXTRA'}
    labels=ROOT/'S218_v2_component_alignment'
    d=keep(labels/'ACCEPTANCE_V1.json');assert d['same_R1_R2_weight_and_epoch'] and d['no_A3_training']
    for seed in read(labels/'REPEAT_DECISION_V1.json')['seeds']:
        keep(labels/f'REPEATS/S{seed}/ACCEPTANCE_V1.json')
    save(ROOT/'resources/REPORT_SCOPE_ACCEPTANCE_V1.json',dict(status='PASS_ALL_BATCH16_NEW_CONTROL_RESEARCH_AND_COST_SCOPES',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),evidence=evidence,
        random_all_three_libraries_retained=random,enterprise_status=enterprise_status,
        S213_S214_S215_S216_S217_S218_all_accounted_for=True,
        no_unfinished_scope_hidden=True,not_a_compute_admission_or_priority_gate=True,
        combined_report_still_requires_all_original_tasks_and_final_visual_review=True))
    print('ALL_NEW_CONTROL_DELIVERY_SCOPES_ACCEPTED',flush=True)

if __name__=='__main__':main()
