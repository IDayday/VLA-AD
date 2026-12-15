"""Archive the expanded-training candidate, then verify its real single-output inference."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import shutil

from checkpoint import TASK, read, save, digest, checked, verify
from fork_policy import fork

BASE='v008-original-residual'
NAME='v009-original-large'
FIT='f002-large-cohort'

def main():
    source=TASK/'fits'/FIT
    run=TASK/'work/f002-fit'
    rec=read(run/'ACCEPTED.json')
    expected={'params_sha256':run/'head.npz','recipe_sha256':source/'recipe.json','training_sha256':source/'train.json',
              'validation_sha256':source/'validation.json','implementation_sha256':source/'train.py','decoder_sha256':source/'calibrate.py'}
    assert rec['status']=='accepted' and not rec['smoke'] and rec['fit']==FIT
    assert rec['train_trajectories']==65536*3 and rec['validation_trajectories']==1024*3
    assert all(digest(f)==rec[k] for k,f in expected.items())
    seal=read(TASK/'records'/FIT/'SOURCE.json')
    assert all(digest(source/file)==sha for file,sha in seal['files'].items())
    target=checked(NAME)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as tmp:
            overlay=Path(tmp);policy=overlay/'policy';policy.mkdir()
            cfg=read(checked(BASE)/'policy/config.json');cfg.update(residual_head=FIT,head_sha256=rec['params_sha256'])
            save(policy/'config.json',cfg);shutil.copyfile(run/'head.npz',policy/'head.npz')
            shutil.copytree(source,overlay/'training');shutil.copyfile(run/'ACCEPTED.json',overlay/'training/FIT.json')
            fork(BASE,NAME,overlay,'保持第一批原视野、残差网络、监督目标与分割；将拟合场景从 16,384 扩至 65,536。')
    verify(NAME)
    assert digest(target/'policy/head.npz')==rec['params_sha256']
    out=TASK/'work/smoke'/NAME
    sr=TASK/'records'/NAME/'smoke.json';sr.parent.mkdir(exist_ok=True)
    cmd=[sys.executable,'-B']
    if not sr.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1')
        subprocess.run(cmd+[TASK/'code/checkpoint.py','run',NAME,target/'manifests/smoke.json',out],env=env,check=True)
        subprocess.run(cmd+[TASK/'code/verify_smoke.py',NAME,out,'--receipt',sr],check=True)
    subprocess.run(cmd+[TASK/'code/index.py'],check=True)
    subprocess.run(cmd+[TASK/'code/audit_archives.py'],check=True)
    subprocess.run(cmd+[TASK/'code/submit_round2.py',NAME,'dev2048'],check=True)
if __name__=='__main__':main()
