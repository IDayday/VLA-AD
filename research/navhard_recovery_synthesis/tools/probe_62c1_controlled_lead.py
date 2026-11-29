"""Paired TRAIN-world replay with a bounded lead speed intervention, CPU only."""
import argparse,copy,json,pickle,time,traceback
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
        v0=float(base.manager.agents[LEAD].velocity);drop=4.;assert v0>drop+1
        checkpoint=pickle.dumps(base);branches={};trace={}
        for mode in ('native','lead_smooth_brake'):
            world=pickle.loads(checkpoint);frames=[copy.deepcopy(expected[0])];speeds=[v0]
            for step in range(1,41):
                actor=world.manager.agents[LEAD];path_before=actor._path;last_progress=float(actor.progress);last_velocity=float(actor.velocity)
                frame=world.advance(np.asarray(expected[step]['ego_rear_axle_state']))
                actor=world.manager.agents[LEAD]
                if mode=='lead_smooth_brake':
                    assert actor._path is path_before,'actor route changed during intervention'
                    u=step/40.;speed=v0-drop*(3*u*u-2*u*u*u);progress=last_progress+.05*(last_velocity+speed)
                    assert actor._path.get_start_progress()<=progress<=actor._path.get_end_progress()
                    actor._state.progress=progress;actor._state.velocity=speed
                    objects,ids=world.snapshot_objects(step);assert LEAD in ids;frame=world_frame(world.ego,objects,step,ids)
                else:assert frame==expected[step],f'native replay changed at step {step}'
                frames.append(frame);speeds.append(float(actor.velocity))
            branches[mode]={'world':frames,'checks':checks(frames,scenario.map_api,initial,controls)};trace[mode]=speeds
        v=np.asarray(trace['lead_smooth_brake']);acc=np.diff(v)/.1;jerk=np.diff(acc)/.1;assert v.min()>=0 and np.abs(acc).max()<=2 and np.abs(jerk).max()<=2
        differences=[]
        for i in range(41):
            x=branches['native']['world'][i];y=branches['lead_smooth_brake']['world'][i];assert x['ego_rear_axle_state']==y['ego_rear_axle_state']
            xx={z['track_token']:z for z in x['actors']};yy={z['track_token']:z for z in y['actors']};assert LEAD in xx and LEAD in yy
            differences.append({'step':i,'lead_xy_difference_m':float(np.linalg.norm(np.asarray(xx[LEAD]['center_xy_heading'][:2])-np.asarray(yy[LEAD]['center_xy_heading'][:2])))})
        report.update(status='passed_component_diagnostic',scene_id=row['scene_id'],lead_token=LEAD,source_row=row,initial_lead_speed_mps=v0,speed_drop_mps=drop,duration_s=4,max_abs_accel_mps2=float(np.abs(acc).max()),max_abs_jerk_mps3=float(np.abs(jerk).max()),lead_difference=differences,speed_traces=trace,source_controls=controls_summary,branch_checks={k:v['checks'] for k,v in branches.items()},method='Override native IDM lead private progress/speed after each native traffic propagation; other actors respond to previous 0.1s state, source logged actors replayed explicitly.')
        (a.output/'worlds.json').write_text(json.dumps(dict(report,branches=branches),allow_nan=False)+'\n')
    except Exception:report.update(status='failed',traceback=traceback.format_exc())
    report['wall_seconds']=time.monotonic()-start;(a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:report.get(k) for k in ('status','initial_lead_speed_mps','max_abs_accel_mps2','max_abs_jerk_mps3','wall_seconds','traceback')}))
    if report['status']!='passed_component_diagnostic':raise SystemExit(1)
if __name__=='__main__':main()
