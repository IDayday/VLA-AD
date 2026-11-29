"""Build zero-lateral matched reference for the BEV-screened be726 TRAIN scene."""
import argparse,json,traceback
from pathlib import Path
import numpy as np
from qualify_joint_traffic import source,qualify,checks,S4,PDMSimulator
from joint_snapshot_scoring import SAMPLING,build_context,evaluate_candidate,custom_safe_recovery_gate
from navsim.evaluate.pdm_score import get_trajectory_as_array
from pdm_grid_pilot import PDMClosedPlanner,BatchIDMPolicy,SPEED,LATERAL
from worldengine_geometry import relative_poses

ROOT=Path(__file__).resolve().parents[1];TOKEN='be72645dc38f5056'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    screen=ROOT/'operations/train_navhard_recovery_bev_20261126/results/summary.json'
    d=json.loads(screen.read_text());r=next(x for x in d['records'] if x['token']==TOKEN)
    assert d['status']=='finished_component_screen' and r['status']=='pdm_component_pass'
    manifest=json.loads((ROOT/'operations/navhard_baseline_selection_20261125/worldengine_front_interaction_probe_20261125/source_manifest.json').read_text())
    row=next(x for x in manifest['rows'] if x['source_train_token']==TOKEN);_,_,initial,_,_,desired=source(row)
    def run(amplitude):
        target=desired[:41].copy();u=np.linspace(0.,1.,41);left=np.stack([-np.sin(target[:,2]),np.cos(target[:,2])],1)
        target[:,:2]+=amplitude*(3*u*u-2*u*u*u)[:,None]*left
        physical=PDMSimulator(S4).simulate_proposals(target[None],initial)[0];yaw=desired[40,2]
        return float((physical[-1,:2]-desired[40,:2])@np.array([-np.sin(yaw),np.cos(yaw)]))
    lo,hi=-2.,2.;assert run(lo)<=0<=run(hi)
    for _ in range(13):
        mid=(lo+hi)/2
        if run(mid)<0:lo=mid
        else:hi=mid
    amplitude=(lo+hi)/2;a.out.mkdir(parents=True,exist_ok=False)
    report={'status':'running','test_data_used':False,'accepted_for_training':False,
      'scope':'BEV reference at calibrated zero lateral; same source as preselected -0.5m branch; no visual or training qualification'}
    try:
        out=a.out/'zero';out.mkdir();result=qualify(row,out,use_source_traffic_lights=True,prefix_lateral_offset_m=amplitude)
        assert abs(result['prefix_perturbation']['actual_lateral_offset_m'])<=.01
        world,scenario,processor,cache=build_context(out/'worlds.json',out/'takeover_world.pkl')
        inputs,init=processor._get_planner_inputs(scenario);planner=PDMClosedPlanner(SAMPLING,SAMPLING,BatchIDMPolicy(15.,SPEED,1.,1.5,1.5,3.),LATERAL[1:],100.)
        planner.initialize(init);trajectory=planner.compute_planner_trajectory(inputs)
        assert trajectory.end_time.time_us>=world.ego.time_point.time_us+4_000_000
        absolute=get_trajectory_as_array(trajectory,SAMPLING,world.ego.time_point)
        local=relative_poses(absolute[5:41:5,:3],world.ego.rear_axle)
        metrics,physical,frames=evaluate_candidate(world,cache,local);future=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
        prefix=json.loads((out/'worlds.json').read_text())['branches']['route_follow']['world'][:41]
        assert frames[0]==prefix[-1] and len(prefix[:-1]+frames)==81
        np.savez_compressed(a.out/'zero_pdm.npz',target_2hz=local,executed_10hz=physical)
        (a.out/'zero_pdm_world.json').write_text(json.dumps(prefix[:-1]+frames,allow_nan=False)+'\n')
        gate=custom_safe_recovery_gate(metrics,future);prefix_collisions=result['takeover_prefix_checks']['ego_collision_instances']
        report.update(status='finished',amplitude_m=amplitude,actual_offset=result['prefix_perturbation'],
           prefix_collision_instances=prefix_collisions,metrics=metrics,custom_gate=gate,combined_prefix_future_pass=bool(gate and not prefix_collisions),future_collision_instances=future['ego_collision_instances'],
           zero_world=str(a.out/'zero_pdm_world.json'),offset_world=r['pdm_world'])
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc());raise
    finally:(a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
