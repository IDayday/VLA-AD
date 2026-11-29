"""Export only official agent observations for a separate v1-model process."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'repos/navsim'))
sys.path.insert(1, str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-per-stage', type=int, default=0)
    args = parser.parse_args()
    cfg = ROOT/'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml'
    scene_filter = instantiate(OmegaConf.load(cfg))
    base = Path('/mnt/navsim')
    synthetic = base/'navhard_two_stage/sensor_blobs'
    original = base/'test_sensor_blobs/test'
    sensors = SensorConfig(cam_f0=[3], cam_b0=[3], cam_l0=[3], cam_r0=[3],
                           cam_l1=[], cam_l2=[], cam_r1=[], cam_r2=[], lidar_pc=[])
    loader = SceneLoader(data_path=base/'test_navsim_logs/test', original_sensor_path=original,
                         synthetic_sensor_path=synthetic, synthetic_scenes_path=base/'navhard_two_stage/synthetic_scene_pickles',
                         scene_filter=scene_filter, sensor_config=sensors)
    groups = [('stage_one', sorted(loader.tokens_stage_one)), ('stage_two', sorted(loader.reactive_tokens_stage_two))]
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'schema':'navhard_observation_only_v1','uses_test_for_baseline_selection':True,
              'uses_test_for_training':False,'limit_per_stage':args.limit_per_stage,'records':[],'errors':[]}
    for group, tokens in groups:
        for token in tokens[:args.limit_per_stage or None]:
            try:
                obs = loader.get_agent_input_from_token(token)
                root = synthetic if group == 'stage_two' else original
                ego = [{'ego_pose':np.asarray(e.ego_pose).tolist(),
                        'ego_velocity':np.asarray(e.ego_velocity).tolist(),
                        'ego_acceleration':np.asarray(e.ego_acceleration).tolist(),
                        'driving_command':np.asarray(e.driving_command).tolist()} for e in obs.ego_statuses]
                cams = {}
                for name in ['cam_f0','cam_b0','cam_l0','cam_r0']:
                    cam = getattr(obs.cameras[-1], name)
                    image_path = root/str(cam.camera_path)
                    assert image_path.is_file() and cam.image is not None
                    cams[name] = {'image_path':str(image_path), 'image_shape':list(cam.image.shape),
                                  'sensor2lidar_rotation':np.asarray(cam.sensor2lidar_rotation).tolist(),
                                  'sensor2lidar_translation':np.asarray(cam.sensor2lidar_translation).tolist(),
                                  'intrinsics':np.asarray(cam.intrinsics).tolist(),
                                  'distortion':np.asarray(cam.distortion).tolist()}
                result['records'].append({'token':token, 'stage':group, 'ego_statuses':ego, 'cameras':cams})
                if len(result['records']) % 100 == 0:
                    print(json.dumps({'stage':group,'exported':len(result['records']),'errors':len(result['errors'])}),flush=True)
            except Exception as exc:
                result['errors'].append({'token':token,'stage':group,'error':repr(exc)})
    result['status'] = 'passed' if not result['errors'] else 'completed_with_errors'
    (args.output/'observations.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status':result['status'],'count':len(result['records']),'errors':result['errors'][:4]}))
    if result['errors']: sys.exit(1)

if __name__ == '__main__': main()
