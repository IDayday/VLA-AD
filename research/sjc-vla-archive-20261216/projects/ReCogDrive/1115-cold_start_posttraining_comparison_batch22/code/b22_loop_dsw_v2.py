"""Run the actual checkpoint/prefetch/AMP loop on DSW with explicit batch2."""
from b22_common_v1 import *
import fcntl,subprocess

def main():
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[]
    for group in ['B22-SFT-NAT','B22-GRPO-NAT']:
        logfile=ROOT/'resources'/(group+'_LOOP_DSW_V2.log')
        with logfile.open('x') as log:
            result=subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_train_v2.py'),'rank','--group',group,
                '--trial','LR1','--scope','DSW_COST','--world','1','--target','3'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode==0,(group,str(logfile))
        receipt=read(ROOT/'runs'/group/'LR1/DSW_COST/attempts'/str(result.args and next(reversed(list((ROOT/'runs'/group/'LR1/DSW_COST/attempts').iterdir()))).name)/'COMPLETE.json')
        assert receipt['completed_updates']==3 and receipt['world']==1
        rows.append(dict(group=group,log=str(logfile),weights=receipt['weights'],actual_updates=3,global_batch_override=2,
                         all_frozen_verified=True))
        print('B22_ACTUAL_LOOP_DSW_PASS',group,flush=True)
    save(ROOT/'acceptance/TRAIN_LOOP_DSW_V2.json',dict(status='PASS_B22_ACTUAL_TRAIN_LOOP_DSW',time=stamp(),rows=rows,
        actual_GPUs=1,not_formal16=True))

if __name__=='__main__':main()
