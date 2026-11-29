"""Check if recent, observed front-camera frames exist; never read future inputs."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repos/navsim'))
sys.path.insert(1,str(ROOT/'repos/ChainFlow-VLA/nuplan-devkit'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SensorConfig

sf=instantiate(OmegaConf.load(ROOT/'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navhard_two_stage.yaml'))
b=Path('/mnt/navsim')
s=SensorConfig(cam_f0=[2,3],cam_b0=[],cam_l0=[],cam_r0=[],cam_l1=[],cam_l2=[],cam_r1=[],cam_r2=[],lidar_pc=[])
loader=SceneLoader(data_path=b/'test_navsim_logs/test',original_sensor_path=b/'test_sensor_blobs/test',
                   synthetic_sensor_path=b/'navhard_two_stage/sensor_blobs',
                   synthetic_scenes_path=b/'navhard_two_stage/synthetic_scene_pickles',scene_filter=sf,sensor_config=s)
report={'records':[],'status':'running','input_scope':'two observed front-camera history frames only; no future frame, label or metric cache'}
for stage,tokens in [('stage_one',sorted(loader.tokens_stage_one)),('stage_two',sorted(loader.reactive_tokens_stage_two))]:
    chosen=[tokens[i*len(tokens)//20] for i in range(20)]
    for token in chosen:
        try:
            inp=loader.get_agent_input_from_token(token)
            entries=[]
            for i in (2,3):
                camera=inp.cameras[i].cam_f0
                assert camera.image is not None
                entries.append({'index':i,'shape':list(camera.image.shape),'path':str(camera.camera_path)})
            report['records'].append({'stage':stage,'token':token,'status':'passed','frames':entries})
        except Exception as e:
            report['records'].append({'stage':stage,'token':token,'status':'failed','error':repr(e)})
report['status']='passed' if all(x['status']=='passed' for x in report['records']) else 'completed_with_failures'
report['counts']={stage:{'tested':sum(x['stage']==stage for x in report['records']),
                         'passed':sum(x['stage']==stage and x['status']=='passed' for x in report['records'])}
                  for stage in ('stage_one','stage_two')}
out=ROOT/'operations/navhard_baseline_selection_20261125/UNIWORLD_FRONT_HISTORY_PROBE.json'
with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'status':report['status'],'counts':report['counts']}))
