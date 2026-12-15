"""Last fail-closed delivery gate for the latest user scope.

All compute and reports must already exist.  This cannot submit jobs, terminate
workers, release instances or rewrite old scientific acceptance.
"""
from b13_common import *
import re
from b13_current_delivery import inspect,check_ref
from b13_finalize_reports import validate_html


def html_checked(artifact,required):
    path=Path(artifact['path']);assert sha(path)==artifact['sha256']
    html=path.read_text();validation=validate_html(path)
    ids=set(re.findall(r'\bid="([^"]+)"',html))
    anchors=re.findall(r'href="#([^"]+)"',html)
    assert anchors and all(anchor in ids for anchor in anchors),path
    assert len(ids)==len(re.findall(r'\bid="([^"]+)"',html)),path
    assert '<nav' in html and '<details' in html and 'position:fixed' in html,path
    assert 'download=' not in html and 'blob:' not in html,path
    for token in required:assert str(token) in html,(path,token)
    return dict(artifact=artifact,HTML_validation=validation,local_navigation_targets_checked=len(anchors),critical_numbers_checked=list(map(str,required)))


def main():
    scope=inspect(strict=True);reportroot=ROOT/'report_rebuild_final_v2'
    ledger=read(reportroot/'REPORT_REPLACEMENT_LEDGER.json')
    assert ledger['status']=='PASS_B13_ALL_CURRENT_REPORTS_REBUILT' and len(ledger['reports'])==14
    assert ledger['scientific_receipts_unchanged'] and ledger['all_computations_precede_rendering']
    primary=read(ROOT/'resources/REPORT_FINALIZATION.json')['finalized_files']
    extensions=read(ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json')['finalized_files']
    grid=read(ROOT/'stage4_il_v1_clean/workflow/USER_GRID_FINAL_ACCEPTANCE.json')
    roles=read(ROOT/'stage4_il_v1_clean/workflow/MAIN_SELECTION.json')
    iltest=roles['statistics']['TEST']['mean']
    required={
        'stage2_strength_and_main_results.html':['92.4074','90.4793','20261028'],
        'stage4_epdms_transfer.html':['90.5778','86.3003','38.8995','20261028','K10'],
        'stage3d_native_core_space.html':['92.4074','92.3640','92.2974','INDEPENDENT_RANDOM384'],
        'stage3b_selection_bridge.html':['90.5475','92.4074','严格串行'],
        'stage4b_il_pdms_transfer.html':[f'{iltest:.4f}',f'{grid["best_TEST"]:.4f}','K16','K32'],
        'stage6_repair_after_synthetic_rl.html':['92.0021','6522','92.4074'],
        'stage8_multi_expert_capacity.html':['92.7577','90.9863','TRAIN','TUNE','TEST','实际额外成本'],
        'stage7_final_summary.html':['92.4074','90.5778','38.8995',f'{iltest:.4f}']}
    required['stage7_deployment_cost.html']=['549.93','483.85','PPU-ZW810E','128','峰值预留']
    checks=[]
    for row in ledger['reports']:
        name=row['name'];registry=primary if name in primary else extensions
        assert registry[name]['artifact']==row['replacement']
        checks.append(html_checked(row['replacement'],required.get(name,[])))
    hgroot=W/'1104-hugsim_core_workflow_evaluation'
    hg=read(hgroot/'resources/FINAL_REPORT_DELIVERY.json')
    assert hg['status']=='PASS_HUGSIM_FINAL_REPORT_FROM_ACCEPTED_EVALUATIONS' and hg['episodes']==26160
    checks.append(html_checked(hg['report'],['17.8245','23.4644','11.6899','19.0570','20261028','26160','HD-score']))
    # A queue COMPLETE is never used as the research gate above. Here it only
    # ensures that no leftover owned compute is silently abandoned at delivery.
    nodes=[];now=datetime.datetime.now(datetime.timezone.utc)
    for pod in read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']:
        live=read(POOL/'nodes'/pod/'LIVE.json');age=(now-datetime.datetime.fromisoformat(live['time'])).total_seconds()
        assert age<600 and live['status']!='FAILED',(pod,live)
        assert not (live['status']=='COMPUTING' and str(live.get('task','')).startswith(('b13_','hg_'))),(pod,live)
        nodes.append(dict(pod=pod,status=live['status'],task=live.get('task'),heartbeat_age_seconds=age))
    cost=read(ROOT/'resources/K32_A_PREPARATION_EXTRA_COST_FINAL.json')
    assert cost['status']=='PASS_DECLARED_K32_A_PREPARATION_ACTUAL_EXTRA_COST_LEDGER'
    assert cost['scientific_ordinary_models_still13'] and cost['no_unselected_FH_or_TEST_selection']
    # Check that recovery did not accidentally change any old scientific receipt.
    for item in scope['accepted_scientific_receipts']:check_ref(item['source'])
    output=dict(status='PASS_B13_FINAL_USER_SCOPE_SCIENCE_AND_REBUILT_DELIVERY',time=stamp(),
        current_compute_scope=scope,reports=checks,report_replacement_ledger=ref(reportroot/'REPORT_REPLACEMENT_LEDGER.json'),
        IL_v2_main=ref(ROOT/'resources/CURRENT_IL_V2_REPORTING_SELECTION.json'),
        IL_v1_main=ref(ROOT/'stage4_il_v1_clean/workflow/MAIN_SELECTION.json'),
        IL_v1_observed_competitor=ref(ROOT/'stage4_il_v1_clean/workflow/USER_COMPETITOR_SELECTION.json'),
        IL_v1_highest_observation=grid['best_TEST'],IL_v1_conditional_E2E_triggered=grid['best_TEST']>92.,
        independent_HUGSIM=ref(hgroot/'resources/FINAL_REPORT_DELIVERY.json'),
        K32_extra_preparation_cost=ref(ROOT/'resources/K32_A_PREPARATION_EXTRA_COST_FINAL.json'),
        authorized_node_snapshot=nodes,instances_residents_and_shared_queue_retained=True,
        no_other_research_directions_started=True,old_E1_not_used_as_formal_main=True,
        TEST_has_been_repeatedly_observed_and_is_not_new_blind_evaluation=True)
    atomic(ROOT/'ACCEPTANCE.json',output,True)
    print('CURRENT_USER_SCOPE_FINAL_DELIVERY_ACCEPTED',len(checks),'reports','ILv1 best',grid['best_TEST'],flush=True)


if __name__=='__main__':main()
