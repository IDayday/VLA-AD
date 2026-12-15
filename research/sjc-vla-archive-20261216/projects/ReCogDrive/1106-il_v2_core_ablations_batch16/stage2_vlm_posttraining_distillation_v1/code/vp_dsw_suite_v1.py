"""Run one real DSW smoke at a time under the shared single-card lock."""
from vp_common import *
import subprocess
if __name__=='__main__':
    records=[]
    for exp in ['S230','S234','S236','S238','S228','S232','S240','S242']:
        target=ROOT/'engineering'/f'{exp}_DSW_v1.log'
        with target.open('x') as f:
            run=subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/vp_smoke_v1.py'),'--experiment',exp,'--scope','dsw_v1'],stdout=f,stderr=subprocess.STDOUT)
        records.append(dict(experiment=exp,returncode=run.returncode,log=str(target)))
        save(ROOT/'resources/DSW_SUITE_LIVE_V1.json',dict(status='RUNNING' if run.returncode==0 else 'NEEDS_REVIEW',time=stamp(),records=records),replace=True)
        print('DSW_SUITE_EVENT',exp,run.returncode,flush=True)
        if run.returncode:raise SystemExit(run.returncode)
    save(ROOT/'acceptance/DSW_SUITE_V1.json',dict(status='PASS_ALL_NINE_TRAINING_PATHS_DSW',records=records,first_S226=ref(ROOT/'engineering/S226/dsw_v1/COMPLETE.json')))
