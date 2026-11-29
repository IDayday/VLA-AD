"""Roll out the fixed -0.5m endpoint and matched zero using LQR+IDM on TRAIN."""
import argparse
import json
from pathlib import Path
from qualify_joint_traffic import qualify

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    calibration=ROOT/'operations/navhard_endpoint_calibration_62c1_20261126/results/summary.json'
    d=json.loads(calibration.read_text());assert d['train_only']
    src=ROOT/'operations/navhard_baseline_selection_20261125/worldengine_62c1_model_action_acquisition_t3_20261125/results/worlds.json'
    row=json.loads(src.read_text())['source_row'];assert row['scene_id']==d['scene_id']
    args.out.mkdir(parents=True,exist_ok=False)
    records={}
    for target,name in [(0.,'zero'),(-.5,'minus_0p5')]:
        match=[x for x in d['outcomes'] if x['target_lateral_m']==target]
        assert len(match)==1 and match[0]['status']=='calibrated_endpoint_only' and abs(match[0]['lateral_error_m'])<=.01
        out=args.out/name;out.mkdir()
        result=qualify(row,out,use_source_traffic_lights=True,prefix_lateral_offset_m=match[0]['amplitude_m'])
        actual=result['prefix_perturbation']['actual_lateral_offset_m']
        assert abs(actual-target)<=.01
        records[name]={'requested_grid_lateral_m':target,'result':result,'world':str(out/'worlds.json'),'checkpoint':str(out/'takeover_world.pkl')}
    (args.out/'summary.json').write_text(json.dumps({'status':'component_worlds_only','test_data_used':False,'accepted_for_training':False,
       'scope':'train source, 0/-0.5m NavHard-grid endpoints, smooth LQR history approximation and reactive IDM; not official dataset generation or training qualified',
       'records':records},indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
