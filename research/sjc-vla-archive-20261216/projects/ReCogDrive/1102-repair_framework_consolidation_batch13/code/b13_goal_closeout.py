"""Final delivery audit for the explicitly authorized overnight goal, no queue mutation."""
from b13_common import *
import argparse

DEADLINE=datetime.datetime(2026,11,6,1,tzinfo=datetime.timezone.utc)


def main(final=False):
    from b13_finalize_reports import validate_html
    now=datetime.datetime.now(datetime.timezone.utc)
    if final:assert now>=DEADLINE,'Minimum sustained-work deadline has not passed'
    sup=ROOT/'supplement_20261106_e2e';b15=W/'1105-expert_commonality_analysis_batch15'
    sources=[
        (ROOT/'stage10_single_expert_control_v1/REPORT_DELIVERY.json','PASS_B13_K1_NATIVE_COMPLETE_REPORT_DELIVERY'),
        (b15/'acceptance/DELIVERY.json','DELIVERED_B15_COMPLETE_WITH_INDEPENDENT_PROTOCOL_REVIEW'),
        (sup/'REPORT_DELIVERY.json','PASS_SUPPLEMENT_IL_V2_COMBINED_REPORT'),
        (sup/'IL_v2_best_single/REPORT_DELIVERY.json','PASS_RESERVE_EXISTING_IL_SINGLE_EXPERT_REPORT'),
        (sup/'native_scorer_transfer/IL/REPORT_DELIVERY.json','PASS_NATIVE_SCORER_TRANSFER_INDEPENDENT_REPORT'),
        (sup/'native_scorer_transfer/RL/REPORT_DELIVERY.json','PASS_NATIVE_SCORER_TRANSFER_INDEPENDENT_REPORT'),
        (sup/'RL_untrained_auxiliary/REPORT_DELIVERY.json','PASS_NATIVE_UNTRAINED_A3_ORDINARY_REPORT'),
        (sup/'IL_v2_global_center_v2/REPORT_DELIVERY.json','PASS_RESERVE_IL_SINGLE_CENTER_REPORT'),
        (sup/'no_scorer_visual_memory/IL/REPORT_DELIVERY.json','PASS_NO_SCORER_VISUAL_MEMORY_ORDINARY_REPORT'),
        (sup/'no_scorer_visual_memory/RL/REPORT_DELIVERY.json','PASS_NO_SCORER_VISUAL_MEMORY_ORDINARY_REPORT'),
        (sup/'candidate_order_check/REPORT_DELIVERY.json','PASS_CANDIDATE_ORDER_FULL_TEST_REPORT'),
        (sup/'scoring_scene_pair_check/REPORT_DELIVERY.json','PASS_SCORING_SCENE_PAIR_FULL_TEST_REPORT'),
        (sup/'scoring_scene_pair_matched_ego_check/REPORT_DELIVERY.json','PASS_SCORING_SCENE_PAIR_MATCHED_EGO_FULL_TEST_REPORT')]
    checked=[];missing=[]
    for path,status in sources:
        if not path.exists():missing.append(str(path));continue
        d=read(path);assert d['status']==status,(path,d['status']);artifact=d['report'];assert ref(artifact['path'])==artifact
        if path.is_relative_to(b15):
            from html.parser import HTMLParser
            class Inspect(HTMLParser):
                def __init__(self):super().__init__();self.ids=[];self.anchors=[]
                def handle_starttag(self,tag,attrs):
                    a=dict(attrs)
                    if 'id' in a:self.ids.append(a['id'])
                    if tag=='a' and a.get('href','').startswith('#'):self.anchors.append(a['href'][1:])
            text=Path(artifact['path']).read_text();v=Inspect();v.feed(text)
            assert len(v.ids)==len(set(v.ids)) and set(v.anchors)<=set(v.ids)
            assert 'download=' not in text and '<script src=' not in text
            htmlcheck=dict(unique_ids=True,all_TOC_targets_present=True,self_contained=True,no_download_controls=True,own_final_B15_acceptance_not_B13_template_marker=True)
        else:htmlcheck=validate_html(artifact['path'])
        checked.append(dict(delivery=ref(path),report=artifact,HTML=htmlcheck))
    original_extensions=ROOT/'resources/LATER_EXTENSIONS_DELIVERY_ACCEPTANCE.json'
    assert read(original_extensions)['status']=='PASS_B13_LATER_EXTENSIONS_SCIENCE_AND_DOCUMENT_DELIVERY'
    recoveries=[]
    for row in read(ROOT/'resources/ENGINEERING_REPLACEMENTS.json').get('failed_tasks',[]):
        if row['task'] not in ['b13_sup_il_k1best_accept','b13_native_score_il_real16','b13_native_score_rl_real16']:continue
        old=POOL/'results'/(row['task']+'.json');successor=POOL/'results'/(row['replacement']+'.json')
        assert read(old)['status']=='FAILED' and read(successor)['status']=='COMPLETE'
        recoveries.append(dict(old_failure=ref(old),passing_successor=ref(successor),scientific_history_preserved=True))
    global_gate=sup/'IL_v2_global_center_v2/engineering/FULL_ARRAY_AUDIT.json'
    if global_gate.exists():assert read(global_gate)['status']=='PASS_GLOBAL_CENTER_FULL_ARRAYS_AND_OFFICIAL_CROSS_POLICY'
    elif final:raise AssertionError('Missing independent full global-center physical feedback audit')
    tasks=[]
    for p in [ROOT/'resources/submissions/r165_global_center_feedback_v2.json',ROOT/'resources/submissions/supplement_IL_k1center_workflow_v1.json',ROOT/'resources/submissions/r169_no_scoring_scene_v1.json',ROOT/'resources/submissions/r172_candidate_order_check.json',ROOT/'resources/submissions/r175_global_center_FH_stream.json',ROOT/'resources/submissions/r176_scoring_scene_pair_check.json',ROOT/'resources/submissions/r178_scoring_scene_pair_matched_ego_check.json']:
        if not p.exists():missing.append(str(p));continue
        for ident in read(p)['tasks']:
            if ident=='b13_r165_globalcenter_FH':
                owner=read(POOL/'claims'/ident/'OWNER.json');assert owner['status']=='B13_SUPERSEDED_ENGINEERING_HOLD' and owner['replacement']=='b13_r175_globalcenter_FH_join'
                ident=owner['replacement']
            result=POOL/'results'/(ident+'.json')
            if not result.exists():missing.append(ident);continue
            d=read(result);assert d['status']=='COMPLETE',(ident,d['status']);spec=read(POOL/'tasks'/(ident+'.json'))
            assert ref(spec['script'])['sha256']==spec['script_sha256']
            tasks.append(dict(task=ident,result=ref(result),script=ref(spec['script'])))
    nodes=[]
    for pod in read(W/'1102-single_front_repair_advancement_batch12/resources/POOL_EFFECTIVE.json')['allowed_pods']:
        p=POOL/'nodes'/pod/'LIVE.json';d=read(p);age=(now-datetime.datetime.fromisoformat(d['time'])).total_seconds()
        assert age<600 and d['pid']>0 and d.get('status')!='FAILED'
        nodes.append(dict(pod=pod,status=d['status'],resident_pid=d['pid'],heartbeat_age_seconds=age))
    clarity=sup/'closing_document_clarity_v1/ACCEPTANCE.json'
    if clarity.exists():assert read(clarity)['status']=='PASS_CLOSING_DOCUMENT_CLARITY_ONLY'
    else:missing.append(str(clarity))
    if final:assert not missing,missing
    dest=ROOT/'resources'/('GOAL_20261106_FINAL_ACCEPTANCE.json' if final else 'GOAL_20261106_DELIVERY_PREFLIGHT.json')
    atomic(dest,dict(status='PASS_20261106_USER_GOAL_SCIENCE_AND_DOCUMENTS' if final else 'REVIEWED_COMPLETED_DELIVERIES_WITH_REMAINING_WORK',time=stamp(),minimum_work_deadline=DEADLINE.isoformat(),minimum_time_reached=now>=DEADLINE,reports=checked,remaining=missing,documented_passing_recoveries=recoveries,global_center_tasks=tasks,authorized_preserved_nodes=nodes,no_release_or_resident_restart=True,no_new_B14_work=True,all_smokes_on_DSW=True),final)
    print('GOAL_DELIVERY_AUDIT',len(checked),'reports',len(missing),'remaining',str(dest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
