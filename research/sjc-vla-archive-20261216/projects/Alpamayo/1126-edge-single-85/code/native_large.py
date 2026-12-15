"""Isolate the effect of the static native camera projections on the expanded residual head."""
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from checkpoint import TASK,read,save,checked,digest,verify
from fork_policy import fork
PARENT='v009-original-large';SOURCE='v004-native-cross';NAME='v017-native-large'
def main():
    for name in (PARENT,SOURCE):verify(name)
    p=checked(PARENT);s=checked(SOURCE);dest=checked(NAME)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as td:
            overlay=Path(td);pol=overlay/'policy';pol.mkdir()
            cfg=read(p/'policy/config.json');sc=read(s/'policy/config.json')
            cfg.update(geometry=sc['geometry'],virtual_views=sc['virtual_views'],inference_sensor='native-ftheta-front-and-cross')
            save(pol/'config.json',cfg)
            for f in ('camera_geometry.py','native_lens.py','native-profile.json'):shutil.copyfile(s/'policy'/f,pol/f)
            impl=(p/'policy/infer_edge.py').read_text();old="        inputs=infer.observations(locator,cfg['model'],model.camera_ids)"
            assert impl.count(old)==1
            (pol/'infer_edge.py').write_text(impl.replace(old,old+"\n        from camera_geometry import apply_geometry\n        apply_geometry(inputs,locator,model,cfg)"))
            fork(PARENT,NAME,overlay,'保持 v009 的扩样头和标准四帧。仅采用 v004 的原车标定重建前与左右交叉广角。')
    verify(NAME);rec=TASK/'records'/NAME;rec.mkdir(exist_ok=True)
    assert digest(p/'policy/head.npz')==digest(dest/'policy/head.npz')
    m=dest/'manifests/smoke.json';o=TASK/'work/smoke'/NAME
    if not (rec/'smoke.json').exists():
        subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',NAME,m,o],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        if int(np.__version__.split('.')[0])==1:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
        sys.path.insert(0,str(dest/'policy'));from calibrate import ResidualHead
        head=ResidualHead(p/'policy/head.npz');errors=[]
        for c in read(m):
            t=c['token'];i=c['frame_index'];history=pickle.loads(Path(c['raw_path']).read_bytes())[i-3:i+1]
            raw=read(TASK/'work/smoke'/SOURCE/(t+'.json'));output=read(o/(t+'.json'))
            assert raw['candidate_count']==output['candidate_count']==1 and output['archive']==digest(dest/'CHECKPOINT.json')
            expected=head(history,np.asarray(raw['plans'][0]));errors.append(float(np.abs(expected-np.asarray(output['plans'][0])).max()))
        assert len(errors)==4 and max(errors)<.0002
        save(rec/'smoke.json',dict(status='accepted',id=NAME,archive=digest(dest/'CHECKPOINT.json'),cases=4,per_scene=errors))
    for f in ('index.py','audit_archives.py'):subprocess.run([sys.executable,'-B',TASK/'code'/f],check=True)
    subprocess.run([sys.executable,'-B',TASK/'code/submit.py',NAME,'dev96'],check=True)
if __name__=='__main__':main()
