"""Concrete equal-update plans from final eligibility and measured fixed64 support."""
import argparse
import collections
import json
import math
import random
from pathlib import Path

from c1_data_contract import load_input_manifest
from joint_vla_training_data import load_plan

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SYNTH = '2021.10.11.05.34.05_veh-50'
REAL_TRAIN = '2021.10.11.07.47.13_veh-50'
DEV_SYNTH = '2021.10.11.08.31.07_veh-50'
REAL_HOLDOUT = '2021.10.05.07.10.04_veh-52'


def qualified(record):
    observation_path = Path(record['observation'])
    obs = json.loads(observation_path.read_text())
    state = observation_path.parent.parent
    teacher_path = state/'teacher_exact_fallback/summary.json'
    teacher = json.loads(teacher_path.read_text())
    visual_path = state/'VISUAL_QUALIFICATION.json'
    visual = json.loads(visual_path.read_text())
    if visual['status'] != 'passed_current_four_camera_visual_review':return None,'visual_unresolved'
    if not teacher['teacher_qualified']:return None,'no_exact_independent_teacher'
    if visual.get('source_fidelity_scope_disposition_required'):
        disposition = json.loads((state/'SYNTHETIC_SCOPE_DISPOSITION.json').read_text())
        assert disposition['synthetic_scope_accepted'] and disposition['world_source']==obs['world_source']
    physical = json.loads(Path(record['physics_summary']).read_text())
    assert physical['status']=='passed' and physical['qualified_candidate_count']==64
    world = json.loads(Path(obs['world_source']).read_text())
    source = world['source_row']
    zero_path = ROOT/'operations/clean_asset_world_pool_20261125/zero'/source['scene_id']/'worlds.json'
    zero = json.loads(zero_path.read_text())
    current = world['branches']['route_follow']['world'][40]['ego_rear_axle_state']
    origin = zero['branches']['route_follow']['world'][40]['ego_rear_axle_state']
    lateral = -(current[0]-origin[0])*math.sin(origin[2])+(current[1]-origin[1])*math.cos(origin[2])
    entry = {'kind':'qualified_joint_recovery','key':obs['key'],'observation':str(observation_path),
             'causal_check':str(state/'observation/CAUSAL_INPUT_CHECK.json'),
             'teacher_summary':str(teacher_path),'visual_qualification':str(visual_path)}
    return {'entry':entry,'parent_session':obs['parent_session'],'source_train_token':obs['source_train_token'],
            'requested_offset_m':world['prefix_perturbation']['desired_lateral_target_m'],
            'incremental_lateral_m':lateral,'feasible_count':physical['feasible_candidate_count'],
            'selected_category':physical['category'],'physics_summary':record['physics_summary']},None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--physics-summary',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    eligible=[];excluded=[];seen=set()
    for path in args.physics_summary:
        source=json.loads(path.read_text())
        assert source['status']=='completed_candidate_physics' and source['test_data_used'] is False
        for record in source['records']:
            assert record['key'] not in seen;seen.add(record['key'])
            assert record['status']=='completed_candidate_physics'
            value,reason=qualified(record)
            if reason:excluded.append({'key':record['key'],'reason':reason})
            else:eligible.append(value)
    recovery=[x for x in eligible if x['parent_session']==TRAIN_SYNTH and x['requested_offset_m']!=0 and abs(x['incremental_lateral_m'])>=.15]
    evaluation=[x for x in eligible if x['parent_session']==DEV_SYNTH]
    groups=collections.defaultdict(list)
    for row in recovery:groups[row['source_train_token']].append(row)
    assert len(recovery)>=8 and len(groups)>=4, 'Continue collection: need8 eligible recovery bundles / at least4 sources'
    quotas={key:0 for key in sorted(groups)};remaining=8
    while remaining:
        for key in quotas:
            if remaining and quotas[key]<len(groups[key]):quotas[key]+=1;remaining-=1
    selected={'random_synthesis':[],'model_selected_synthesis':[]}
    rng=random.Random(20261125)
    for source in quotas:
        values=sorted(groups[source],key=lambda x:x['entry']['key']);rng.shuffle(values)
        selected['random_synthesis'].extend(values[:quotas[source]])
        selected['model_selected_synthesis'].extend(sorted(values,key=lambda x:x['feasible_count'])[:quotas[source]])
    manifest=ROOT/'data/manifests/chainflow_first13_train_inputs_20261125.json'
    c1=load_input_manifest(manifest)
    real=[{'kind':'qualified_real_rehearsal','manifest':str(manifest),'key':row['key']}
          for row in c1['records'] if row['source_kind']=='source_real' and row['parent_session']==REAL_TRAIN]
    real.sort(key=lambda x:x['key']);assert len(real)==2
    exposure_by_parent={}
    for arm in ['real_only','random_synthesis','model_selected_synthesis']:
        examples=[] if arm=='real_only' else selected[arm]
        entries=real+[x['entry'] for x in examples]
        schedule=[]
        for i in range(50):
            if i%2==0:schedule.append(real[(i//2)%2]['key'])
            elif arm=='real_only':schedule.append(real[((i//2)+1)%2]['key'])
            else:schedule.append(examples[(i//2)%8]['entry']['key'])
        plan={'schema':'joint_vla_g_first_pilot_v1','test_data_used':False,'formal_experiment':False,
              'initialization':'public_ChainFlow_stage2_navtrainval_9485','arm':arm,'seed':20261125,'lr':2e-5,
              'optimization_sessions':sorted([TRAIN_SYNTH,REAL_TRAIN]),
              'optimization_holdout_sessions':sorted([DEV_SYNTH,REAL_HOLDOUT]),
              'records':entries,'schedule':schedule,'round':1,
              'protocol':str(ROOT/'refine-logs/VLA_G_FIRST_PILOT_PROTOCOL_20261125.md')}
        path=args.output/(arm+'_plan.json');path.write_text(json.dumps(plan,indent=2)+'\n')
        _,rows=load_plan(path)
        assert len(schedule)==50
        if arm!='real_only':
            source_by_key={x['entry']['key']:x['source_train_token'] for x in examples}
            exposure_by_parent[arm]=dict(collections.Counter(source_by_key[k] for k in schedule[1::2]))
        path.chmod(0o444)
    assert exposure_by_parent['random_synthesis']==exposure_by_parent['model_selected_synthesis']
    cohort={'status':'concrete_matched_plans_prepared_pending_secondary_review','test_data_used':False,
            'training_launch_ready':False,'qualified_recovery_pool':recovery,'qualified_evaluation_pool':evaluation,
            'all_qualified_states':eligible,'excluded':excluded,'source_quotas':quotas,'selected':selected,
            'synthesis_exposure_by_parent':exposure_by_parent,'optimizer_updates_per_arm':50}
    (args.output/'COHORT_AND_SELECTION.json').write_text(json.dumps(cohort,indent=2)+'\n')
    eval_inputs={'schema':'joint_vla_policy_inputs_v1','test_data_used':False,
                 'rows':[dict(observation=x['entry']['observation'],causal_check=x['entry']['causal_check'],role='optimization_holdout_evaluation') for x in evaluation]}
    (args.output/'evaluation_inputs.json').write_text(json.dumps(eval_inputs,indent=2)+'\n')
    print(json.dumps({'recovery_pool':len(recovery),'sources':len(groups),'selected_per_arm':8,'evaluation_states':len(evaluation),'excluded':len(excluded)}))


if __name__=='__main__':main()
