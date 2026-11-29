"""CPU64-candidate continuations with explicit visual/teacher applicability."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]


def one(task):
    result = {'key':task['key'],'test_data_used':False,'training_accepted':False}
    try:
        state = Path(task['observation']).parent.parent
        target = state/'teacher_exact_fallback/summary.json'
        teacher = json.loads(target.read_text())
        assert teacher['status'] in ['passed_snapshot_teacher_components','no_teacher_passing_current_components']
        output = Path(task['output'])
        output.mkdir(parents=True)
        with (output/'scoring.log').open('x') as log:
            subprocess.run([sys.executable,str(ROOT/'tools/score_joint_vla_candidates.py'),
                '--predictions-summary',task['prediction_summary'],'--teacher-summary',str(target),
                '--output',str(output/'physics')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
        scored = json.loads((output/'physics/summary.json').read_text())
        visual_path = state/'VISUAL_QUALIFICATION.json'
        visual = json.loads(visual_path.read_text()) if visual_path.exists() else {}
        visual_pass = visual.get('status') == 'passed_current_four_camera_visual_review'
        disposition_path = state/'SYNTHETIC_SCOPE_DISPOSITION.json'
        disposition = json.loads(disposition_path.read_text()) if disposition_path.exists() else {}
        scope_pass = not visual.get('source_fidelity_scope_disposition_required',False) or disposition.get('synthetic_scope_accepted') is True
        applicable = visual_pass and scope_pass
        obs = json.loads(Path(task['observation']).read_text())
        world = json.loads(Path(obs['world_source']).read_text())
        result.update(status='completed_candidate_physics',physics_summary=str(output/'physics/summary.json'),
                      observation=task['observation'],teacher_summary=str(target),visual_qualification=str(visual_path),
                      parent_session=obs['parent_session'],source_train_token=obs['source_train_token'],
                      prefix_perturbation=world.get('prefix_perturbation'),
                      raw_protocol_category=scored['category'],
                      feasible_candidate_count=scored['feasible_candidate_count'],
                      candidate_count=scored['candidate_count'],
                      teacher_qualified=teacher['teacher_qualified'],
                      visual_scope_passed=visual_pass,synthetic_scope_passed=scope_pass,
                      capability_evidence_applicable=applicable,
                      training_pool_eligible=applicable and teacher['teacher_qualified'],
                      native_selected_metrics=scored['selected_metrics'])
    except Exception:
        import traceback
        result.update(status='failed',traceback=traceback.format_exc())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions-summary',type=Path,required=True)
    parser.add_argument('--policy-inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4,choices=[1,2,3,4])
    args = parser.parse_args()
    prediction = json.loads(args.predictions_summary.read_text())
    inputs = json.loads(args.policy_inputs.read_text())
    assert prediction['status']=='passed' and prediction['test_data_used'] is False
    if prediction['trained_policy_checkpoint'] is None:
        assert prediction['public_single_state_parity_exact'] is True
    roles = {str(Path(x['observation']).resolve()):x.get('role') for x in inputs['rows']}
    tasks=[]
    for row in prediction['records']:
        summary=json.loads(Path(row['prediction_summary']).read_text())
        obs=summary['source_observation']
        assert obs in roles
        if roles[obs]=='public_parity_control_only_not_training':continue
        tasks.append(dict(row,observation=obs,output=str(args.output/row['key'])))
    args.output.mkdir(parents=True,exist_ok=False)
    result={'status':'running','test_data_used':False,'GPU_hours':0,'training_accepted':False,
            'source_predictions':str(args.predictions_summary.resolve()),'records':[]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(one,tasks):
            result['records'].append(record)
            (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps(record),flush=True)
    result['status']='completed_candidate_physics' if all(x['status']!='failed' for x in result['records']) else 'completed_with_failures'
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':main()
