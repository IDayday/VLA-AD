"""Freeze the trained vision-conditioned single-output adapter and verify online/archive equivalence."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from checkpoint import TASK,checked,verify,digest,read,save
from fork_policy import fork

PARENT='v009-original-large'
NAME='v010-original-visual'
FIT=TASK/'fits/f003-vision'
RUN=TASK/'work/f003-fit'
def implementation(base):
    impl=(base/'policy/infer_edge.py').read_text()
    substitutions=[("    for c in cases[args.rank::args.ranks]:","    from front_features import FrontFeatures\n    from visual_head import VisualHead\n    from PIL import Image\n    visual_encoder=FrontFeatures(model)\n    refinement=VisualHead(HERE/'visual-head.npz')\n    for c in cases[args.rank::args.ranks]:"),
      ("        plans=[]","        current=inputs['camera_images']['camera_front_wide_120fov'][-1]\n        embedding=visual_encoder(Image.fromarray(np.asarray(current.image)))\n        plans=[]"),
      ("            plan=calibrate(history,infer.trajectory(prediction))","            parent=calibrate(history,infer.trajectory(prediction))\n            plan=refinement(history,parent,embedding)")]
    for before,after in substitutions:
        assert impl.count(before)==1;impl=impl.replace(before,after)
    return impl

def archive():
    base=checked(PARENT);verify(PARENT)
    rc=read(RUN/'ACCEPTED.json')
    assert rc['status']=='accepted' and not rc['smoke'] and rc['train']==65536*3 and rc['val']==1024*3
    assert rc['parent']==digest(base/'CHECKPOINT.json') and rc['params']==digest(RUN/'visual-head.npz')
    for key,file in [('extractor','front_features.py'),('implementation','visual_head.py'),('training','train.py')]:
        assert rc[key]==digest(FIT/file)
    source=read(TASK/'records/f003-vision/FIT_SOURCE.json')
    assert all(digest(FIT/name)==sha for name,sha in source['files'].items())
    if not checked(NAME).exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as temp:
            overlay=Path(temp);pol=overlay/'policy';pol.mkdir()
            cfg=read(base/'policy/config.json');cfg.update(visual_calibration='f003-vision',visual_params=rc['params'],visual_input='current standard CAM_F0')
            save(pol/'config.json',cfg)
            shutil.copyfile(RUN/'visual-head.npz',pol/'visual-head.npz')
            for n in ('front_features.py','visual_head.py'):shutil.copyfile(FIT/n,pol/n)
            (pol/'infer_edge.py').write_text(implementation(base))
            td=overlay/'training/visual';td.mkdir(parents=True)
            for f in FIT.iterdir():
                if f.is_file():shutil.copyfile(f,td/f.name)
            shutil.copyfile(RUN/'ACCEPTED.json',td/'FIT.json')
            shutil.copyfile(TASK/'records/f003-vision/FIT_SOURCE.json',td/'SOURCE.json')
            fork(PARENT,NAME,overlay,'在扩样头上加入 Edge 冻结视觉编码器的当前前视区域特征，每个种子只对原有一条轨迹做修正。')
    verify(NAME)
    assert digest(checked(NAME)/'policy/visual-head.npz')==rc['params']

def check(name=NAME):
    from PIL import Image
    import pickle
    base=checked(PARENT);pol=checked(name);rec=TASK/'records'/name;rec.mkdir(exist_ok=True)
    sys.path[:0]=[str(pol/'policy')]
    from visual_head import VisualHead
    from calibrate import ResidualHead
    inp=pol/'manifests/smoke.json';output=TASK/'work/smoke'/name
    subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',name,inp,output],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
    with np.load(TASK/'work/f003-vision-smoke/rank-00/000000.npz') as dat:
        embeddings=dict(zip(dat['tokens'].tolist(),dat['image'],strict=True))
    rows=read(inp);tokens={c['token'] for c in rows};archive_paths={}
    for f in sorted((TASK.parent/'1121-first-baselines/work/navsim/formal').glob('*-edge-single-tune-*/plan.json')):
        m=read(f);r=m['ranks']
        for i,c in enumerate(m['cases']):
            if c['token'] in tokens:archive_paths[c['token']]=f.parent/f'rank-{i%r:02}'/'predictions'/f'{i//r:06}.json'
    assert archive_paths.keys()==tokens==embeddings.keys()
    head=ResidualHead(base/'policy/head.npz');refine=VisualHead(pol/'policy/visual-head.npz')
    errors=[]
    for c in rows:
        t=c['token'];i=c['frame_index'];history=pickle.loads(Path(c['raw_path']).read_bytes())[i-3:i+1]
        assert history[-1]['token']==t
        old=read(archive_paths[t]);assert old['seeds'][0]==20261121 and old['candidate_count']==1
        expected=refine(history,head(history,np.asarray(old['plans'][0])),embeddings[t])
        fresh=read(output/(t+'.json'));assert fresh['archive']==digest(pol/'CHECKPOINT.json') and fresh['seeds']==[20261121] and fresh['candidate_count']==1
        errors.append(float(np.abs(np.asarray(fresh['plans'][0])-expected).max()))
    assert max(errors)<=.0002,errors
    save(rec/'smoke.json',dict(status='accepted',id=name,archive=digest(pol/'CHECKPOINT.json'),source=digest(inp),cases=4,max_abs=max(errors),per_scene=errors))
if __name__=='__main__':
    archive();check()
