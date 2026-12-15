"""Archive a safely bound single-output residual fit, then verify its real inference."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import shutil

from checkpoint import TASK, read, save, digest, checked, verify
from fork_policy import fork

def main(run_spec):
    spec=read(run_spec)
    name=spec['version']
    fit=spec['fit']
    parent=spec['parent']
    source=TASK/'fits'/fit
    run=TASK/'work'/spec['result_directory']
    assert read(source/'recipe.json')['parent_policy']==parent
    rec=read(run/'ACCEPTED.json')
    expected={'params_sha256':run/'head.npz','recipe_sha256':source/'recipe.json','training_sha256':source/'train.json',
              'validation_sha256':source/'validation.json','implementation_sha256':source/'train.py','decoder_sha256':source/'calibrate.py'}
    assert rec['status']=='accepted' and not rec['smoke'] and rec['fit']==fit
    assert rec['train_trajectories']==read(source/'split.json')['train']['tokens']*3 and rec['validation_trajectories']==read(source/'split.json')['validation']['tokens']*3
    assert all(digest(f)==rec[k] for k,f in expected.items())
    seal=read(TASK/'records'/fit/'SOURCE.json')
    assert all(digest(source/file)==sha for file,sha in seal['files'].items())
    target=checked(name)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=TASK/'work') as tmp:
            overlay=Path(tmp);policy=overlay/'policy';policy.mkdir()
            cfg=read(checked(parent)/'policy/config.json');cfg.update(residual_head=fit,head_sha256=rec['params_sha256'])
            save(policy/'config.json',cfg);shutil.copyfile(run/'head.npz',policy/'head.npz')
            shutil.copyfile(source/'calibrate.py',policy/'calibrate.py')
            shutil.copytree(source,overlay/'training');shutil.copyfile(run/'ACCEPTED.json',overlay/'training/FIT.json')
            fork(parent,name,overlay,spec['change'])
    verify(name)
    assert digest(target/'policy/head.npz')==rec['params_sha256']
    assert digest(target/'policy/calibrate.py')==rec['decoder_sha256']
    out=TASK/'work/smoke'/name
    sr=TASK/'records'/name/'smoke.json';sr.parent.mkdir(exist_ok=True)
    cmd=[sys.executable,'-B']
    if not sr.exists():
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1')
        subprocess.run(cmd+[TASK/'code/checkpoint.py','run',name,target/'manifests/smoke.json',out],env=env,check=True)
        subprocess.run(cmd+[TASK/'code/verify_smoke.py',name,out,'--receipt',sr],check=True)
    subprocess.run(cmd+[TASK/'code/index.py'],check=True)
    subprocess.run(cmd+[TASK/'code/audit_archives.py'],check=True)
    subprocess.run(cmd+[TASK/'code/submit_round2.py',name,'dev2048'],check=True)
if __name__=='__main__':main(Path(sys.argv[1]))
