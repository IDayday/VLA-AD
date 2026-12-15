"""Archive the three-camera single-trajectory head and compare direct inference to separate frozen stages."""
from pathlib import Path
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from checkpoint import TASK,read,save,checked,digest,verify
from fork_policy import fork
FIT=TASK/'fits/f007-three-views';ROOT=TASK/'work/f007-fit'
NAME='v015-three-views';PARENT='v010-original-visual';TRAJECTORY='v009-original-large'
def main():
    verify(PARENT);verify(TRAJECTORY);r=read(ROOT/'ACCEPTED.json');base=checked(PARENT)
    assert r['status']=='accepted' and not r['smoke'] and r['train']==196608 and r['val']==3072
    assert r['params']==digest(ROOT/'visual-head.npz') and r['parent']==digest(checked(TRAJECTORY)/'CHECKPOINT.json')
    for k,file in [('implementation','visual_head.py'),('side_implementation','side_features.py'),('training','train.py')]:
        assert r[k]==digest(FIT/file)
    source=read(TASK/'records/f007-three-views/SOURCE.json')
    assert all(digest(FIT/f)==h for f,h in source['files'].items())
    target=checked(NAME)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as td:
            overlay=Path(td);pol=overlay/'policy';pol.mkdir()
            cfg=read(base/'policy/config.json');cfg.update(visual_calibration='f007-three-views',visual_params=r['params'],visual_input='current CAM_F0, CAM_L0, CAM_R0')
            save(pol/'config.json',cfg)
            for n in ('side_features.py','visual_head.py'):shutil.copyfile(FIT/n,pol/n)
            shutil.copyfile(ROOT/'visual-head.npz',pol/'visual-head.npz')
            impl=(base/'policy/infer_edge.py').read_text()
            for old,new in [("    visual_encoder=FrontFeatures(model)","    from side_features import SideFeatures\n    side_encoder=SideFeatures(model)\n    visual_encoder=FrontFeatures(model)"),
                  ("        embedding=visual_encoder(Image.fromarray(np.asarray(current.image)))","        embedding=visual_encoder(Image.fromarray(np.asarray(current.image)))\n        left=inputs['camera_images']['camera_cross_left_120fov'][-1].image\n        right=inputs['camera_images']['camera_cross_right_120fov'][-1].image\n        sides=side_encoder(Image.fromarray(np.asarray(left)),Image.fromarray(np.asarray(right)))"),
                  ('refinement(history,parent,embedding)','refinement(history,parent,embedding,sides)')]:
                assert impl.count(old)==1;impl=impl.replace(old,new)
            (pol/'infer_edge.py').write_text(impl)
            train=overlay/'training/surround';shutil.copytree(FIT,train);shutil.copyfile(ROOT/'ACCEPTED.json',train/'FIT.json')
            shutil.copyfile(TASK/'records/f007-three-views/SOURCE.json',train/'SOURCE.json')
            fork(PARENT,NAME,overlay,'视觉头增加标准当前左前、右前两相机区域特征，与前视观测共同校准原有一条轨迹。')
    verify(NAME);rec=TASK/'records'/NAME;rec.mkdir(exist_ok=True)
    if (rec/'smoke.json').exists():assert read(rec/'smoke.json')['archive']==digest(target/'CHECKPOINT.json');return
    m=target/'manifests/smoke.json';out=TASK/'work/smoke'/NAME
    subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',NAME,m,out],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),check=True)
    sys.path.insert(0,str(target/'policy'));from visual_head import VisualHead
    head=VisualHead(target/'policy/visual-head.npz')
    def embs(path):
        with np.load(path,allow_pickle=False) as u:return dict(zip(u['tokens'].tolist(),u['image'],strict=True))
    front=embs(TASK/'work/f003-vision-smoke/rank-00/000000.npz');sides=embs(TASK/'work/f007-sides-smoke/rank-00/000000.npz')
    err=[]
    if int(np.__version__.split('.')[0])==1:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    for c in read(m):
        t=c['token'];i=c['frame_index'];h=pickle.loads(Path(c['raw_path']).read_bytes())[i-3:i+1];assert h[-1]['token']==t
        parent=read(TASK/'work/smoke'/TRAJECTORY/(t+'.json'));fresh=read(out/(t+'.json'))
        assert fresh['archive']==digest(target/'CHECKPOINT.json') and fresh['candidate_count']==1 and fresh['seeds']==[20261121]
        expected=head(h,np.asarray(parent['plans'][0]),front[t],sides[t]);err.append(float(np.abs(expected-np.asarray(fresh['plans'][0])).max()))
    assert len(err)==4 and max(err)<.0002
    save(rec/'smoke.json',dict(status='accepted',id=NAME,archive=digest(target/'CHECKPOINT.json'),cases=4,max_abs=max(err),per_scene=err))
if __name__=='__main__':main()
