from pathlib import Path
import shutil
import sys
import tempfile
from checkpoint import TASK,read,save,checked,verify,digest
from fork_policy import fork
from visual_archive import check
FIT='f008-visual-axles';PARENT='v010-original-visual';VERSION='v016-visual-axles'
def main():
    verify(PARENT);p=checked(PARENT);d=TASK/'fits'/FIT;r=TASK/'work/f008-fit';info=read(r/'ACCEPTED.json')
    assert info['status']=='accepted' and not info['smoke'] and info['train']==3*65536 and info['val']==3*1024
    assert info['parent']==digest(checked('v009-original-large')/'CHECKPOINT.json')
    assert info['params']==digest(r/'visual-head.npz') and info['implementation']==digest(p/'policy/visual_head.py') and info['training']==digest(d/'train.py')
    source=read(TASK/'records'/FIT/'SOURCE.json');assert source['deployment_parent']==PARENT
    assert all(digest(d/key)==value for key,value in source['files'].items())
    dest=checked(VERSION)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as tmp:
            overlay=Path(tmp);policy=overlay/'policy';policy.mkdir()
            cfg=read(p/'policy/config.json');cfg.update(visual_calibration=FIT,visual_params=info['params']);save(policy/'config.json',cfg)
            shutil.copyfile(r/'visual-head.npz',policy/'visual-head.npz')
            sub=overlay/'training/visual_axles';shutil.copytree(d,sub);shutil.copyfile(r/'ACCEPTED.json',sub/'FIT.json')
            shutil.copyfile(TASK/'records'/FIT/'SOURCE.json',sub/'SOURCE.json')
            fork(PARENT,VERSION,overlay,'保持 v010 当前前视特征和模型结构，训练视觉头时额外监督前后轴横向偏差。')
    verify(VERSION);assert digest(dest/'policy/visual-head.npz')==info['params']
    check(VERSION)
if __name__=='__main__':main()
