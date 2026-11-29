"""BEV-first TRAIN-only screening; rendering follows only qualified futures."""
import argparse
import json
import traceback
from pathlib import Path
import numpy as np
from qualify_joint_traffic import source,qualify,checks,S4,PDMSimulator
from joint_snapshot_scoring import SAMPLING,build_context,evaluate_candidate,custom_safe_recovery_gate
from navsim.evaluate.pdm_score import get_trajectory_as_array
from pdm_grid_pilot import PDMClosedPlanner,BatchIDMPolicy,SPEED,LATERAL
from worldengine_geometry import relative_poses

ROOT=Path(__file__).resolve().parents[1]
TOKENS=('be72645dc38f5056','d2555081410e5cb8','4663427b76535770','5a7637c707425411')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    src=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_front_interaction_probe_20261125/source_manifest.json'
    manifest=json.loads(src.read_text());assert manifest['test_data_used'] is False
    rows={x['source_train_token']:x for x in manifest['rows']};assert all(t in rows for t in TOKENS)
    a.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','test_data_used':False,'accepted_for_training':False,'fixed_source_tokens':TOKENS,
      'scope':'BEV-only PDM first-pass on four pre-screened TRAIN scenes including one known front-vehicle source; approximate NavHard lateral -0.5m endpoint, no human trajectory retrieval, no visual or training qualification','records':[]}
    try:
        for token in TOKENS:
            item={'token':token,'status':'running'};report['records'].append(item)
            try:
                row=rows[token];_,_,initial,_,_,desired=source(row)
                def run(amplitude):
                    target=desired[:41].copy();u=np.linspace(0.,1.,41);smooth=3*u*u-2*u*u*u
                    left=np.stack([-np.sin(target[:,2]),np.cos(target[:,2])],axis=1);target[:,:2]+=amplitude*smooth[:,None]*left
                    physical=PDMSimulator(S4).simulate_proposals(target[None],initial)[0];yaw=desired[40,2];d=physical[-1,:2]-desired[40,:2]
                    return float(d@np.array([-np.sin(yaw),np.cos(yaw)]))
                lo,hi=-2.,2.;v0,v1=run(lo),run(hi);item['bracket_m']=[v0,v1]
                if not v0<=-.5<=v1:item['status']='target_not_bracketed';continue
                for _ in range(13):
                    mid=(lo+hi)/2
                    if run(mid)<-.5:lo=mid
                    else:hi=mid
                amplitude=(lo+hi)/2;item['amplitude_m']=amplitude
                out=a.out/token;out.mkdir();result=qualify(row,out,use_source_traffic_lights=True,prefix_lateral_offset_m=amplitude)
                item['actual_offset']=result['prefix_perturbation'];item['prefix_collision_instances']=result['takeover_prefix_checks']['ego_collision_instances']
                item['initial_reactive_idm_actor_ids']=result['initial_IDM_actor_ids']
                if abs(item['actual_offset']['actual_lateral_offset_m']+.5)>.01:item['status']='endpoint_tolerance_failed';continue
                if item['prefix_collision_instances']:item['status']='prefix_collision';continue
                world,scenario,processor,cache=build_context(out/'worlds.json',out/'takeover_world.pkl');assert world.step==40
                inputs,init=processor._get_planner_inputs(scenario)
                planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
                planner.initialize(init);trajectory=planner.compute_planner_trajectory(inputs)
                assert trajectory.end_time.time_us>=world.ego.time_point.time_us+4_000_000
                absolute=get_trajectory_as_array(trajectory,SAMPLING,world.ego.time_point);assert absolute.shape==(41,11)
                local=relative_poses(absolute[5:41:5,:3],world.ego.rear_axle)
                metrics,physical,frames=evaluate_candidate(world,cache,local)
                physical_checks=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
                gate=custom_safe_recovery_gate(metrics,physical_checks)
                prefix=json.loads((out/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
                assert frames[0]==prefix[-1] and len(prefix[:-1]+frames)==81
                np.savez_compressed(out/'pdm.npz',target_2hz=local,executed_10hz=physical)
                (out/'pdm_world.json').write_text(json.dumps(prefix[:-1]+frames,allow_nan=False)+'\n')
                item.update(status='pdm_component_pass' if gate else 'pdm_component_fail',metrics=metrics,
                    future_overlap_instances=physical_checks['ego_collision_instances'],pdm_world=str(out/'pdm_world.json'))
            except Exception:
                item.update(status='failed',traceback=traceback.format_exc())
            print(json.dumps({'token':token,'status':item['status']}),flush=True)
        report['status']='finished_component_screen'
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        (a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
