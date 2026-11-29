"""Read-only official v2 NavHard input inventory, without trajectory labels."""
import json
import sys
import datetime
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'repos/navsim'))
sys.path.insert(1, str(ROOT / 'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig

cfg = ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml'
scene_filter = instantiate(OmegaConf.load(cfg))
base = Path('/mnt/navsim')
loader = SceneLoader(data_path=base / 'test_navsim_logs/test',
    original_sensor_path=base / 'test_sensor_blobs/test',
    synthetic_sensor_path=base / 'navhard_two_stage/sensor_blobs',
    synthetic_scenes_path=base / 'navhard_two_stage/synthetic_scene_pickles',
    scene_filter=scene_filter, sensor_config=SensorConfig.build_no_sensors())
stage1 = set(loader.tokens_stage_one)
stage2 = set(loader.reactive_tokens_stage_two)
expected1 = set(scene_filter.tokens)
expected2 = set(scene_filter.reactive_synthetic_initial_tokens)
commands = Counter()
for token in stage1:
    agent = loader.get_agent_input_from_token(token)
    commands[tuple(int(x) for x in agent.ego_statuses[-1].driving_command)] += 1
result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'devkit': str((ROOT/'repos/navsim').resolve()), 'filter': str(cfg),
    'stage_one_count': len(stage1), 'stage_one_expected': len(expected1),
    'stage_one_missing': sorted(expected1-stage1), 'stage_one_extra': sorted(stage1-expected1),
    'stage_two_reactive_count': len(stage2), 'stage_two_expected': len(expected2),
    'stage_two_missing': sorted(expected2-stage2), 'stage_two_extra': sorted(stage2-expected2),
    'stage_one_driving_commands': {str(k):v for k,v in commands.items()},
    'uses_test_for_baseline_selection': True, 'uses_test_for_training': False,
    'checks_sensor_image_files': False, 'computes_model_or_scores': False}
out = ROOT/'operations/navhard_baseline_selection_20261125/data_inventory.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
