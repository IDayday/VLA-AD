"""Cross-check cached four-pose inputs against both official NAVSIM loaders."""
import json
import pickle
from pathlib import Path
import sys
import numpy as np
task=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(task.parent/'1121-first-baselines/code/navsim'))
from score import runtime
version=int(sys.argv[1])
runtime(version)
from navsim.common.dataclasses import AgentInput, SensorConfig
index=task/'work/index'
rows=json.loads((index/'TRAIN.json').read_text())
worst=0
for token,log,i in rows[::max(1,len(rows)//16)][:16]:
    with open(index/f'{log}.inputs.pkl','rb') as f: root,_,items=pickle.load(f)
    with open(Path('/mnt/data/navsim/trainval_navsim_logs/trainval')/f'{log}.pkl','rb') as f: frames=pickle.load(f)
    obs=AgentInput.from_scene_dict_list(frames[i-3:i+1],Path(root),4,SensorConfig.build_no_sensors())
    expected=np.array([s.ego_pose for s in obs.ego_statuses]); actual=items[i][0]
    np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-6)
    assert obs.ego_statuses[-1].driving_command.argmax()==items[i][1]
    worst=max(worst,float(np.max(np.abs(expected-actual))))
print(json.dumps(dict(version=version,samples=16,max_abs_error=worst)))
