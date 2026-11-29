"""Bind an existing physics teacher to a separately rendered diagnostic input."""
import json,pickle
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion
from joint_snapshot_scoring import build_context,rebase_local_poses
ROOT=Path(__file__).resolve().parents[1]
def main():
 b=ROOT/'operations/navhard_baseline_selection_20261125';p=b/'worldengine_62c1_controlled_t2p5_teacher_20261125/results/summary.json';original=json.loads(p.read_text());assert original['status']=='passed_snapshot_teacher_components' and original['teacher_qualified'] and not original['test_data_used'] and not original['accepted_for_training']
 obs_path=b/'worldengine_62c1_controlled_t2p5_observation_20261125/observation/summary.json';obs=json.loads(obs_path.read_text());assert obs['status']=='diagnostic_observation_built_pending_causal_feature_check' and not obs['accepted_for_training'] and not obs['test_data_used']
 c=json.loads((obs_path.parent.parent/'CAUSAL_INPUT_CHECK.json').read_text());assert c['status']=='passed_CPU_causal_observation_inputs' and Path(c['source_observation']).resolve()==obs_path.resolve()
 observed_world=json.loads(Path(obs['world_source']).read_text());teacher_world=json.loads(Path(original['worlds']).read_text());step=obs['takeover_step'];assert step==25 and teacher_world['takeover_step']==step and observed_world['branches']['route_follow']['world'][:step+1]==teacher_world['branches']['route_follow']['world'][:step+1]
 world,scenario,processor,cache=build_context(original['worlds'],original['checkpoint']);assert world.step==step
 with Path(obs['metadata_path']).open('rb') as f:frames=pickle.load(f)
 assert len(frames)==4 and frames[-1]['timestamp']==teacher_world['branches']['route_follow']['world'][step]['timestamp_us']
 physical=list(world.ego.rear_axle.serialize());native=[*frames[-1]['ego2global_translation'][:2],Quaternion(frames[-1]['ego2global_rotation']).yaw_pitch_roll[0]]
 with np.load(original['teacher_path'],allow_pickle=False) as a:
  exact=np.array(a['teacher_physical_frame']);rollout=np.array(a['physical_rollout']);prior_native=np.array(a['teacher'])
 assert exact.shape==(8,3) and rollout.shape==(41,11) and np.isfinite(exact).all()
 new_native=rebase_local_poses(exact,physical,native);roundtrip=rebase_local_poses(new_native,native,physical);error=float(np.max(np.abs(roundtrip-exact)));assert error<1e-8
 out=b/'worldengine_62c1_controlled_t2p5_teacher_observation_binding_20261125';out.mkdir(exist_ok=False);target=out/'teacher.npz';np.savez_compressed(target,teacher=new_native,teacher_physical_frame=exact,physical_rollout=rollout)
 bound=dict(original,observation=str(obs_path.resolve()),teacher_path=str(target.resolve()),accepted_for_training=False,original_teacher_summary=str(p.resolve()),binding_scope='Diagnostic coordinate-only rebasing of previously qualified physical teacher; no model input uses teacher, no quality or training acceptance',physical_to_observation_rebase_roundtrip_error=error,physical_origin=physical,native_origin=native,original_native_target_difference=float(np.max(np.abs(prior_native-new_native))))
 with (out/'summary.json').open('x') as f:json.dump(bound,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({k:bound[k] for k in ['status','teacher_qualified','physical_to_observation_rebase_roundtrip_error','original_native_target_difference','binding_scope']}))
if __name__=='__main__':main()
