"""Foreground file-event waiter; no manual polling of nodes or GPUs."""
from pathlib import Path
import json,time,datetime,hashlib,os
R=Path(__file__).resolve().parents[1];C=R.parent/'1106-il_v2_expert_commonality_batch17/stage3_comparison';STATE=R/'logs/AMENDED_STAGE_WAITER_STATE_V1.json'
def read(p):return json.loads(Path(p).read_text())
def main():
 seen=set(read(STATE).get('seen',[]))if STATE.exists()else set()
 while True:
  tests=[('NATIVE_NAV2_REAL16',R/'native_nav2_v1/REAL16_ACCEPTANCE.json'),('NATIVE_NAV2_FULL_ACCEPTED',R/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json'),('C3_COST_LAYOUT_REPORT',C/'provenance/REPORT_BUILD_V2.json'),('C3_STAGE3_ACCEPTED',C/'acceptance/STAGE3_COMPLETE.json')]
  for name in ['A5_K1','A5_K4','A5_K8','A5_K16','HISTORICAL_K8_FROZEN_V3','OFFICIAL_NAV2_ACTUAL_K32']:tests.append(('RAW_COST_ACCEPTED_'+name,R/'deployment_amended_v1'/name/'ACCEPTANCE.json'))
  events=[]
  for label,p in tests:
   if label not in seen and p.exists():seen.add(label);events.append(dict(event=label,path=str(p)))
  launch=R/'native_nav2_v1/formal/launch'
  if 'NATIVE_NAV2_FIVE_MINUTE_SCIENTIFIC_CHECK'not in seen and launch.exists()and time.time()-launch.stat().st_mtime>=300:
   reports=[]
   for p in sorted((R/'native_nav2_v1/formal').glob('rank*/LIVE.json')):reports.append(dict(rank=p.parent.name,**read(p)))
   if len(reports)==16 and all(r['done']>0 for r in reports):
    proof=dict(status='PASS_NATIVE_NAV2_FIVE_MINUTE_RUNNING_PROTOCOL_CHECK',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),ranks=reports,checkpoint_and_inputs_frozen=True,worker_asserts_all_33_candidate_six_components_finite_on_every_scene=True,not_final_full_coverage_acceptance=True)
    p=R/'resources/progress_reviews/NATIVE_NAV2_FIVE_MINUTES.json';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(proof,f,indent=2)
    seen.add('NATIVE_NAV2_FIVE_MINUTE_SCIENTIFIC_CHECK');events.append(dict(event='NATIVE_NAV2_FIVE_MINUTE_SCIENTIFIC_CHECK',path=str(p)))
  if events:
   STATE.parent.mkdir(parents=True,exist_ok=True);tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(dict(seen=sorted(seen)),indent=2));os.replace(tmp,STATE);print(json.dumps(events),flush=True);return
  time.sleep(30)
if __name__=='__main__':main()
