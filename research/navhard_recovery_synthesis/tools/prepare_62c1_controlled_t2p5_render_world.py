"""Create matched t2.5 history-only renderer inputs from a verified CPU probe."""
import json
from pathlib import Path
from qualify_joint_traffic import source,checks
from joint_world import load_world_checkpoint
ROOT=Path(__file__).resolve().parents[1]
def main():
 base=ROOT/'operations/navhard_baseline_selection_20261125';snap=base/'worldengine_62c1_controlled_lead_t2p5_snapshot_20261125/results';parent=json.loads((snap/'worlds.json').read_text());summary=json.loads((snap/'summary.json').read_text());assert parent['status']==summary['status']=='passed_component_diagnostic' and parent['no_op_hook_exact_native_parity'] and parent['replan_steps'];assert not parent['test_data_used']
 row=parent['source_row'];assert row['research_split']=='train' and row['official_navtrain_membership'];world=load_world_checkpoint(snap/'takeover_world_t2p5.pkl');assert world.step==25
 _,scenario,_,_,_,_=source(row);target=base/'worldengine_62c1_controlled_t2p5_render_inputs_20261125';target.mkdir(exist_ok=False)
 outputs={}
 for mode in ('lead_smooth_brake',):
  frames=parent['branches'][mode]['world'][:26];assert len(frames)==26
  gate=checks(frames,scenario.map_api,world.initial,world.traffic_controls);assert not gate['ego_collision_instances'] and gate.get('metric_protocol_valid',gate['signal_assumption_passed'])
  output={'status':'component_rollout_completed','test_data_used':False,'accepted_for_training':False,'teacher_qualified':False,'source_row':row,'takeover_step':25,'traffic_control_protocol':parent['source_controls']['protocol'],'takeover_prefix_checks':gate,'branches':{'route_follow':{'world':frames}},'scope':'History-only matched ego, controlled/native lead diagnostic. No future or teacher; may contain objects without separate rendering assets. Not training accepted.'}
  p=target/(mode+'.json');p.write_text(json.dumps(output,allow_nan=False)+'\n');outputs[mode]=str(p.resolve())
 assert all(parent['branches']['native']['world'][i]['ego_rear_axle_state']==parent['branches']['lead_smooth_brake']['world'][i]['ego_rear_axle_state'] for i in range(26))
 (target/'summary.json').write_text(json.dumps({'status':'prepared_not_rendered','test_data_used':False,'accepted_for_training':False,'outputs':outputs},indent=2)+'\n');print(json.dumps(outputs))
if __name__=='__main__':main()
