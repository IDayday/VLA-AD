"""Deploy v009's weights on the previously validated wide-camera adapter as an isolated checkpoint."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from checkpoint import TASK,read,save,checked,verify,digest
from fork_policy import fork
NAME='v014-wide-large';PARENT='v009-original-large';WIDE='v007-wide-residual'
def main():
    for v in (PARENT,WIDE):verify(v)
    p=checked(NAME);base=checked(PARENT);wide=checked(WIDE)
    if not p.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as td:
            overlay=Path(td);d=overlay/'policy';d.mkdir()
            cfg=read(base/'policy/config.json');wc=read(wide/'policy/config.json')
            cfg.update(geometry=wc['geometry'],inference_sensor=wc['inference_sensor'])
            save(d/'config.json',cfg);shutil.copyfile(wide/'policy/infer_edge.py',d/'infer_edge.py')
            fork(PARENT,NAME,overlay,'仅将已经扩样训练的单轨迹头的前向图像更换为 v000 的三路合成广角；权重与 v009 相同。')
    verify(NAME)
    assert digest(p/'policy/head.npz')==digest(base/'policy/head.npz')
    out=TASK/'records'/NAME;out.mkdir(exist_ok=True)
    smoke=TASK/'work/smoke'/NAME;rc=out/'smoke.json'
    if not rc.exists():
        subprocess.run([sys.executable,'-B',TASK/'code/checkpoint.py','run',NAME,p/'manifests/smoke.json',smoke],
              env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),check=True)
        subprocess.run([sys.executable,'-B',TASK/'code/verify_smoke.py',NAME,smoke,'--receipt',rc],check=True)
    subprocess.run([sys.executable,'-B',TASK/'code/index.py'],check=True)
    subprocess.run([sys.executable,'-B',TASK/'code/audit_archives.py'],check=True)
    subprocess.run([sys.executable,'-B',TASK/'code/submit.py',NAME,'dev96'],check=True)
if __name__=='__main__':main()
