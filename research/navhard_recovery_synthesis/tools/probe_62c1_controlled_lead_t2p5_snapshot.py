"""Paired TRAIN-world replay with a bounded lead speed intervention, CPU only."""
import argparse,copy,json,pickle,time,traceback,types
from pathlib import Path
import numpy as np
from joint_world import JointWorld,world_frame
from qualify_joint_traffic import source,checks
from source_traffic_lights import canonical_source_control_schedule
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_near_lead_62c1_physics_20261125'
LEAD='0ff1b06cf6175b56'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'status':'running','test_data_used':False,'optimizer_updates':0,'accepted_for_training':False,'scope':'Same source-following ego state and common initial world, native IDM vs lead controlled speed decrease on its same IDM path. Not a rendered sample, teacher, policy input, actor-actor safety certificate or NavHard result.'}
    try:
        row=json.loads((BASE/'source_manifest.json').read_text())['rows'][0];assert row['source_train_token']=='62c1b2b3e013541a' and row['research_split']=='train' and row['official_navtrain_membership']
        parent=json.loads((BASE/'results'/row['scene_id']/'worlds.json').read_text());expected=parent['branches']['route_follow']['world'];assert not parent['test_data_used']
        _,scenario,initial,times,logged,_=source(row);controls,controls_summary=canonical_source_control_schedule(scenario,80)
        base=JointWorld(initial,logged,scenario.map_api,times,set(row['editable_vehicle_asset_ids']),traffic_controls=controls);assert LEAD in base.manager.agents
        objects,ids=base.snapshot_objects(0);assert world_frame(initial,objects,0,ids)==expected[0]
        v0=float(base.manager.agents[LEAD].velocity);drop=10.;assert v0>drop+1
        checkpoint=pickle.dumps(base);branches={};trace={}
        for mode in ('native','native_noop_hook','lead_smooth_brake'):
            world=pickle.loads(checkpoint);frames=[copy.deepcopy(expected[0])];speeds=[v0];replans=[];geometry_errors=[]
            for step in range(1,41):
                actor=world.manager.agents[LEAD];path_before=actor._path;previous_center=actor.agent.center;calls=[]
                if mode=='lead_smooth_brake':
                    def intervention(self,lead_agent,tspan):
                        assert abs(tspan-.1)<1e-12 and not calls;calls.append(1)
                        if self._path is not path_before:replans.append(step)
                        current=self._path.get_state_at_progress(self.progress)
                        continuity=float(np.hypot(current.x-previous_center.x,current.y-previous_center.y))
                        heading_error=abs((current.heading-previous_center.heading+np.pi)%(2*np.pi)-np.pi)
                        assert continuity<.02 and heading_error<.02, f'route reset discontinuity {continuity} {heading_error}'
                        limit=self.end_segment.speed_limit_mps
                        if limit is not None and limit>0:self._policy.target_velocity=limit
                        u=step/40.;speed=v0-drop*(3*u*u-2*u*u*u)
                        progress=float(self.progress)+.05*(float(self.velocity)+speed)
                        assert self._path.get_start_progress()<=progress<=self._path.get_end_progress()
                        self._state.progress=progress;self._state.velocity=speed;self._requires_state_update=True
                    actor.propagate=types.MethodType(intervention,actor)
                elif mode=='native_noop_hook':
                    original_propagate=actor.propagate
                    def noop(self,lead_agent,tspan):
                        assert not calls;calls.append(1);return original_propagate(lead_agent,tspan)
                    actor.propagate=types.MethodType(noop,actor)
                try:frame=world.advance(np.asarray(expected[step]['ego_rear_axle_state']))
                finally:
                    if mode in ('native_noop_hook','lead_smooth_brake'):del actor.propagate
                actor=world.manager.agents[LEAD]
                if mode=='lead_smooth_brake':
                    assert len(calls)==1
                    desired=actor._path.get_state_at_progress(actor.progress);actual=actor.agent.center
                    assert np.hypot(desired.x-actual.x,desired.y-actual.y)<1e-8
                    assert abs(actor.velocity-(v0-drop*(3*(step/40.)**2-2*(step/40.)**3)))<1e-8
                    geometry_error=world.manager.agent_occupancy.get(LEAD).hausdorff_distance(actor.projected_footprint);geometry_errors.append(float(geometry_error));assert geometry_error<=2e-5
                    exported=next(x for x in frame['actors'] if x['track_token']==LEAD)
                    assert np.hypot(exported['center_xy_heading'][0]-actual.x,exported['center_xy_heading'][1]-actual.y)<1e-8
                    assert abs(np.linalg.norm(exported['velocity_xy'])-actor.velocity)<1e-8
                else:
                    if mode=='native_noop_hook':assert len(calls)==1
                    assert frame==expected[step],f'native replay changed at step {step}'
                frames.append(frame);speeds.append(float(actor.velocity))
                if mode=='lead_smooth_brake' and step==25:
                    assert 'propagate' not in actor.__dict__
                    (a.output/'takeover_world_t2p5.pkl').write_bytes(pickle.dumps(world))
            branches[mode]={'world':frames,'checks':checks(frames,scenario.map_api,initial,controls),'replan_steps':replans,'max_occupancy_geometry_error_m':max(geometry_errors,default=0.)};trace[mode]=speeds
        assert branches['native_noop_hook']['world']==branches['native']['world']
        assert branches['lead_smooth_brake']['replan_steps'], 'controlled branch did not exercise route reset'
        v=np.asarray(trace['lead_smooth_brake']);acc=np.diff(v)/.1;jerk=np.diff(acc)/.1;assert v.min()>=0 and np.abs(acc).max()<=4 and np.abs(jerk).max()<=4
        differences=[]
        for i in range(41):
            x=branches['native']['world'][i];y=branches['lead_smooth_brake']['world'][i];assert x['ego_rear_axle_state']==y['ego_rear_axle_state']
            xx={z['track_token']:z for z in x['actors']};yy={z['track_token']:z for z in y['actors']};assert LEAD in xx and LEAD in yy
            differences.append({'step':i,'lead_xy_difference_m':float(np.linalg.norm(np.asarray(xx[LEAD]['center_xy_heading'][:2])-np.asarray(yy[LEAD]['center_xy_heading'][:2])))})
        prior=json.loads((ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_controlled_lead_v3_20261125/results/worlds.json').read_text())
        assert branches['lead_smooth_brake']['world']==prior['branches']['lead_smooth_brake']['world'], 'replay of reviewed controlled branch changed'
        assert (a.output/'takeover_world_t2p5.pkl').exists()
        report.update(status='passed_component_diagnostic',scene_id=row['scene_id'],lead_token=LEAD,source_row=row,initial_lead_speed_mps=v0,speed_drop_mps=drop,duration_s=4,max_abs_accel_mps2=float(np.abs(acc).max()),max_abs_jerk_mps3=float(np.abs(jerk).max()),lead_difference=differences,speed_traces=trace,source_controls=controls_summary,branch_checks={k:v['checks'] for k,v in branches.items()},no_op_hook_exact_native_parity=True,replan_steps=branches['lead_smooth_brake']['replan_steps'],max_occupancy_geometry_error_m=branches['lead_smooth_brake']['max_occupancy_geometry_error_m'],method='Per-step override of lead propagate inside native sequential manager after plan_route and before occupancy update; actor order affects whether other actors see updated state; speed limit bookkeeping preserved, path continuity/cache/occupancy checked. Source actors not managed by IDM replayed explicitly.')
        (a.output/'worlds.json').write_text(json.dumps(dict(report,branches=branches),allow_nan=False)+'\n')
    except Exception:report.update(status='failed',traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:report.get(k) for k in ('status','initial_lead_speed_mps','max_abs_accel_mps2','max_abs_jerk_mps3','wall_seconds','traceback')}))
    if report['status']!='passed_component_diagnostic':raise SystemExit(1)
if __name__=='__main__':main()
