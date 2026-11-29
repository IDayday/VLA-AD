"""Build two official metric caches, isolated from model inference."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/navsim'))
sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

base=Path('/mnt/navsim')
root=ROOT/'operations/navhard_baseline_selection_20261125'
source=json.loads((root/'input_smoke_v1/observations.json').read_text())
assert source['status']=='passed' and len(source['records'])==2
scene_filter=instantiate(OmegaConf.load(ROOT/'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml'))
loader=SceneLoader(data_path=base/'test_navsim_logs/test',original_sensor_path=base/'test_sensor_blobs/test',
    synthetic_sensor_path=base/'navhard_two_stage/sensor_blobs',synthetic_scenes_path=base/'navhard_two_stage/synthetic_scene_pickles',
    scene_filter=scene_filter,sensor_config=SensorConfig.build_no_sensors())
out=root/'official_metric_smoke_v1'
out.mkdir(parents=True,exist_ok=False)
processor=MetricCacheProcessor(cache_path=out,force_feature_computation=True,
    proposal_sampling=TrajectorySampling(num_poses=40,interval_length=0.1))
result={'status':'running','records':[],'uses_test_for_training':False,'scope':'official v2 metric cache smoke; not a benchmark result'}
for item in source['records']:
    scene=loader.get_scene_from_token(item['token'])
    scenario=NavSimScenario(scene,map_root=os.environ['NUPLAN_MAPS_ROOT'],map_version='nuplan-maps-v1.0')
    entry=processor.compute_and_save_metric_cache(scenario)
    assert entry is not None
    result['records'].append({'token':item['token'],'stage':item['stage'],'cache_metadata':str(entry)})
result['status']='passed'
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
