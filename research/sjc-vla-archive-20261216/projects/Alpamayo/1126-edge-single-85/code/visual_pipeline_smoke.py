"""Exercise the final image-to-one-plan wiring on DSW before the large frozen fit arrives."""
from pathlib import Path
import os
import pickle
import shutil
import subprocess
import sys
import numpy as np
from checkpoint import TASK,checked,digest,read,save,verify
from visual_archive import FIT,PARENT,implementation
def main():
    parent=checked(PARENT);verify(PARENT)
    root=TASK/'work/f003-end-to-end-debug';policy=root/'policy';policy.mkdir(parents=True,exist_ok=True)
    smokeparams=TASK/'work/f003-fit-smoke/visual-head.npz';cp=parent/'policy'
    assert read(smokeparams.parent/'ACCEPTED.json')['smoke']
    for f in cp.iterdir():
        if f.name=='infer_edge.py':continue
        dest=policy/f.name
        if not dest.exists():dest.symlink_to(f,target_is_directory=f.is_dir())
    (policy/'infer_edge.py').write_text(implementation(parent))
    for n,f in [('visual-head.npz',smokeparams),('front_features.py',FIT/'front_features.py'),('visual_head.py',FIT/'visual_head.py')]:
        if not (policy/n).exists():(policy/n).symlink_to(f)
    sr=TASK/'records/f003-vision/DSW_PIPELINE.json'
    evidence=dict(parent=digest(parent/'CHECKPOINT.json'),params=digest(smokeparams),entry=digest(policy/'infer_edge.py'),
                  visual_source=digest(FIT/'front_features.py'),decoder=digest(FIT/'visual_head.py'))
    binding=root/'binding.json';save(binding,evidence)
    manifest=parent/'manifests/smoke.json'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',EDGE_CACHE=str(TASK/'work/cache'),ALPAMAYO_ROOT=str(TASK.parent),EDGE_ARCHIVE_SHA256=digest(binding))
    subprocess.run(['bash',policy/'launch.sh',manifest,root/'predictions'],env=env,check=True)
    sys.path[:0]=[str(policy)]
    from visual_head import VisualHead
    model=VisualHead(smokeparams)
    with np.load(TASK/'work/f003-vision-smoke/rank-00/000000.npz') as data:
        images=dict(zip(data['tokens'].tolist(),data['image'],strict=True))
    result={}
    if int(np.__version__.split('.')[0])==1:sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    for c in read(manifest):
        t=c['token'];i=c['frame_index']
        history=pickle.loads(Path(c['raw_path']).read_bytes())[i-3:i+1]
        parent_prediction=read(TASK/'work/smoke'/PARENT/(t+'.json'));assert parent_prediction['candidate_count']==1
        fresh=read(root/'predictions'/(t+'.json'));assert fresh['candidate_count']==1 and fresh['seeds']==[20261121] and fresh['archive']==digest(binding)
        expected=model(history,np.asarray(parent_prediction['plans'][0]),images[t])
        difference=np.abs(expected-np.asarray(fresh['plans'][0]))
        assert np.isfinite(difference).all()
        result[t]=float(difference.max())
    assert len(result)==4 and max(result.values())<=.0002,result
    save(sr,dict(status='accepted',kind='DSW wiring only, debug weights trained on 4 TRAIN tokens',endpoints=4,seed=20261121,
        max_absolute=max(result.values()),per_scene=result,evidence=evidence,manifest=digest(manifest)))
if __name__=='__main__': main()
