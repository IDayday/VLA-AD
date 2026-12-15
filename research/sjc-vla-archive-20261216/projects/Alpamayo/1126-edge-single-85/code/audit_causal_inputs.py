"""Run the accepted checkpoint on four physical observations stripped of every other source field."""
from pathlib import Path
import os
import pickle
import subprocess
import sys
import numpy as np
from checkpoint import TASK,checked,read,save,digest,verify
DEFAULT_VERSION='v010-original-visual'
VIEWS=('CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2')
EGO=('token','timestamp','ego2global_translation','ego2global_rotation','ego_dynamic_state','driving_command')
def main(name=DEFAULT_VERSION):
    verify(name);p=checked(name)
    root=TASK/'work/final-causal-inputs'
    if name!=DEFAULT_VERSION:root=root/name
    root.mkdir(parents=True,exist_ok=True)
    if int(np.__version__.split('.')[0])==1:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    cases=[]
    for c in read(p/'manifests/smoke.json'):
        token=c['token'];folder=root/token;photos=folder/'images';photos.mkdir(parents=True,exist_ok=True)
        raw=pickle.loads(Path(c['raw_path']).read_bytes());i=c['frame_index']
        frames=raw[i-3:i+1];assert len(frames)==4 and frames[-1]['token']==token
        minimal=[]
        for t,frame in enumerate(frames):
            observed={k:frame[k] for k in EGO};cams={}
            for view in VIEWS:
                original=frame['cams'][view];src=Path(c['sensor_root'])/original['data_path']
                dest=photos/f'{t}-{view}{src.suffix}';assert src.is_file()
                if dest.exists():assert dest.resolve()==src.resolve()
                else:dest.symlink_to(src)
                cams[view]=dict(data_path=dest.name,cam_intrinsic=original['cam_intrinsic'])
            observed['cams']=cams;minimal.append(observed)
        rawfile=folder/'four-frames.pkl';rawfile.write_bytes(pickle.dumps(minimal,pickle.HIGHEST_PROTOCOL))
        cases.append(dict(token=token,frame_index=3,raw_path=str(rawfile),sensor_root=str(photos)))
    m=root/'locators.json';save(m,cases)
    out=root/'predictions'
    subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',name,m,out],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),check=True)
    errors=[]
    for c in cases:
        t=c['token'];ref=read(TASK/'work/smoke'/name/(t+'.json'));pred=read(out/(t+'.json'))
        assert ref['archive']==pred['archive']==digest(p/'CHECKPOINT.json') and pred['candidate_count']==1 and pred['seeds']==[20261121]
        diff=np.asarray(pred['plans'][0])-np.asarray(ref['plans'][0])
        errors.append(dict(token=t,xy_m=float(np.max(np.linalg.norm(diff[:,:2],axis=1))),yaw_rad=float(np.max(np.abs(diff[:,2])))))
    assert max(x['xy_m'] for x in errors)<.0002 and max(x['yaw_rad'] for x in errors)<.0002
    save(TASK/'records'/name/'causal-input-check.json',dict(status='accepted',version=name,archive=digest(p/'CHECKPOINT.json'),
          real_cases=len(cases),seed=20261121,rows_per_log=4,physical_views=list(VIEWS),ego_fields=list(EGO),
          camera_fields=['data_path','cam_intrinsic'],manifest=digest(m),future_rows=0,metric_cache_locators=0,expert_trajectory_fields=0,checks=errors))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else DEFAULT_VERSION)
