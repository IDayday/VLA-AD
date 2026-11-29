"""Evaluate one selected VLA trajectory against its exact saved TRAIN world."""
import argparse,json
from pathlib import Path
import numpy as np
from joint_snapshot_scoring import build_context,evaluate_candidate,rebase_local_poses,custom_safe_recovery_gate
from qualify_joint_traffic import checks

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    pred_path=ROOT/'operations/be726_chainflow_offset_infer_20261126/predictions/summary.json'
    obs_path=ROOT/'operations/be726_chainflow_histories_20261126/results/minus_0p5/summary.json'
    source=ROOT/'operations/train_navhard_recovery_bev_20261126/results/be72645dc38f5056'
    prediction=json.loads(pred_path.read_text());observation=json.loads(obs_path.read_text())
    assert prediction['status']=='passed' and prediction['schema']=='chainflow_joint_state_prediction_v1'
    assert not prediction['test_data_used'] and prediction['optimizer_updates']==0
    assert Path(prediction['source_observation']).resolve()==obs_path.resolve()
    assert Path(observation['world_source']).resolve()==(source/'worlds.json').resolve()
    world,scenario,_,cache=build_context(source/'worlds.json',source/'takeover_world.pkl')
    with np.load(prediction['prediction_path']) as f:
        idx=int(f['selected_index']);scores=f['composite_scores'];selected=f['selected']
        assert idx==prediction['selected_index']==int(scores.argmax()) and np.array_equal(selected,f['proposals'][idx])
    local=rebase_local_poses(selected,prediction['native_observation_xy_heading'],list(world.ego.rear_axle.serialize()))
    metrics,physical,frames=evaluate_candidate(world,cache,local)
    physical_checks=checks(frames,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
    gate=custom_safe_recovery_gate(metrics,physical_checks)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'selected.npz',local_2hz=local,executed_10hz=physical)
    (a.out/'selected_world.json').write_text(json.dumps(frames,allow_nan=False)+'\n')
    summary={'status':'selected_diagnostic_scored','test_data_used':False,'accepted_for_training':False,
      'prediction':str(pred_path),'observation':str(obs_path),'worlds':str(source/'worlds.json'),'selected_index':idx,
      'metrics':metrics,'custom_gate':gate,'collision_instances':physical_checks['ego_collision_instances'],
      'scope':'one selected VLA trajectory on one TRAIN synthetic image with known defects; privileged reactive scoring, not official EPDMS, training evidence, or general ranking; normalized progress not compared'}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
