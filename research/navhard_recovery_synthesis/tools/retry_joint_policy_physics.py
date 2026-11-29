"""Re-evaluate only prior failed cases under an explicit float/safety contract."""
import concurrent.futures
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
old=ROOT/'operations/g_first_round1_candidate_physics_20261125/results/summary.json'
evaluation=ROOT/'operations/g_first_pilot_round1_policy_eval_20261125'
out=ROOT/'operations/g_first_round1_candidate_physics_retry_20261125/results'
report=json.loads(old.read_text())
failed=[x for x in report['records'] if x['status']=='failed']
assert report['status']=='completed_with_failures' and len(report['records'])==99 and len(failed)==6
assert len({(r['arm'],r['key']) for r in failed})==6
tasks=[]
for item in failed:
    arm=item['arm']; rows=json.loads((evaluation/arm/'predictions/summary.json').read_text())['records']
    matches=[x for x in rows if x['key']==item['key']];assert len(matches)==1
    pred=Path(matches[0]['prediction_summary']); details=json.loads(pred.read_text())
    obs=Path(details['source_observation']);target=obs.parent.parent/'teacher_exact_fallback/summary.json'
    assert pred.is_file() and obs.is_file() and target.is_file()
    tasks.append({'arm':arm,'key':item['key'],'analysis_partition':item['analysis_partition'],
                  'prediction_summary':str(pred),'observation':str(obs),'teacher_summary':str(target)})
out.mkdir(parents=True,exist_ok=False)

def one(task):
    result=dict(task,test_data_used=False,training_accepted=False)
    dest=out/task['arm']/task['key'];dest.mkdir(parents=True,exist_ok=False)
    try:
        command=[sys.executable,str(ROOT/'tools/score_joint_vla_candidates_tolerant_v2.py'),
                 '--predictions-summary',task['prediction_summary'],'--teacher-summary',task['teacher_summary'],
                 '--output',str(dest/'physics')]
        with (dest/'scoring.log').open('x') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
        scored=json.loads((dest/'physics/summary.json').read_text())
        assert scored['status']=='passed' and scored['candidate_count']==64
        state=Path(task['observation']).parent.parent
        visual_path=state/'VISUAL_QUALIFICATION.json'
        visual=json.loads(visual_path.read_text()) if visual_path.exists() else {}
        visual_pass=visual.get('status')=='passed_current_four_camera_visual_review'
        disposition_path=state/'SYNTHETIC_SCOPE_DISPOSITION.json'
        disposition=json.loads(disposition_path.read_text()) if disposition_path.exists() else {}
        scope_pass=not visual.get('source_fidelity_scope_disposition_required',False) or disposition.get('synthetic_scope_accepted') is True
        obs=json.loads(Path(task['observation']).read_text())
        world=json.loads(Path(obs['world_source']).read_text())
        teacher=json.loads(Path(task['teacher_summary']).read_text())
        result.update(status='completed_candidate_physics',physics_summary=str((dest/'physics/summary.json').resolve()),
                      raw_protocol_category=scored['category'],feasible_candidate_count=scored['feasible_candidate_count'],
                      teacher_replay_comparison=scored['teacher_replay_comparison'],
                      visual_qualification=str(visual_path),parent_session=obs['parent_session'],
                      source_train_token=obs['source_train_token'],prefix_perturbation=world.get('prefix_perturbation'),
                      candidate_count=scored['candidate_count'],teacher_qualified=teacher['teacher_qualified'],
                      visual_scope_passed=visual_pass,synthetic_scope_passed=scope_pass,
                      capability_evidence_applicable=visual_pass and scope_pass,
                      training_pool_eligible=visual_pass and scope_pass and teacher['teacher_qualified'],
                      native_selected_metrics=scored['selected_metrics'])
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc())
    return result

summary={'status':'running','source_failed_summary':str(old.resolve()),'records':[],
         'test_data_used':False,'GPU_hours':0,'optimizer_updates':0,'workers':2,
         'scope':'only the six prior failed cases; original raw outputs retained'}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for result in pool.map(one,tasks):
        summary['records'].append(result)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({'arm':result['arm'],'key':result['key'],'status':result['status']}),flush=True)
summary['status']='passed' if len(summary['records'])==6 and all(r['status']=='completed_candidate_physics' for r in summary['records']) else 'completed_with_failures'
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if summary['status']!='passed':raise SystemExit(1)
