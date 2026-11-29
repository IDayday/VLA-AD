"""Supplement existing TRAIN pilot with sampled actor-pair overlap evidence."""
import json
from pathlib import Path
from joint_vla_training_data import load_plan
from audit_62c1_road_user_pair_collisions import scan,ROOT

def main():
 planpath=ROOT/'operations/g_first_pilot_round1_prepared_20261125/random_synthesis_plan.json';plan,rows=load_plan(planpath);assert not plan['test_data_used'];results=[]
 for entry in plan['records']:
  if entry['kind']!='qualified_joint_recovery':continue
  row=rows[entry['key']];world=json.loads(Path(row['world_source']).read_text());assert not world['test_data_used'] and row['research_split']=='train';step=row['takeover_step'];prefix=world['branches']['route_follow']['world'][:step+1];assert prefix[-1]['step']==step
  teacher_path=Path(row['teacher_path']).parent/'teacher_world.json';teacher=json.loads(teacher_path.read_text()) if teacher_path.exists() else None
  p=scan(prefix);t=scan(teacher) if teacher is not None else None
  results.append({'key':entry['key'],'source_train_token':row['source_train_token'],'session':row['parent_session'],'world_source':row['world_source'],'prefix':p,'teacher_world_path':str(teacher_path) if teacher is not None else None,'teacher_future':t,'annotation_scope':row['annotation_scope']})
 out={'status':'completed_sampled_overlap_audit','test_data_used':False,'sample_count':len(results),'records':results,'scope':'TRAIN pilot metadata only; sampled 10 Hz pairwise BEV boxes for explicit vehicles/pedestrians/bicycles, excludes ego and static obstacles, no 3D-height/fault/unannotated-actor judgement. Overlap is a quality diagnostic, not proof of physical collision or a model effect.'};assert results
 target=ROOT/'operations/navhard_baseline_selection_20261125/WORLDENGINE_PRIOR_PILOT_PAIRWISE_ROAD_USER_AUDIT.json'
 with target.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({'samples':len(results),'prefix_with_overlaps':sum(x['prefix']['count']>0 for x in results),'future_available':sum(x['teacher_future'] is not None for x in results),'future_with_overlaps':sum(x['teacher_future'] is not None and x['teacher_future']['count']>0 for x in results)}))
if __name__=='__main__':main()
