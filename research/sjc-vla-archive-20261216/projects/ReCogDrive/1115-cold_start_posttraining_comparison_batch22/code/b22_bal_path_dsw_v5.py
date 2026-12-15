"""Actual fresh BAL labels + own GT / reward inputs, one update on DSW only."""
from b22_common_v1 import *
import fcntl,subprocess,math

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);rows=[]
        for kind in ['SFT','GRPO']:
            group='B22-'+kind+'-BAL';trial='PATH_DSW_V5';cfg=dict(read(ROOT/'configs'/group/'LR1_R8.json'),trial=trial,
                global_batch=2,updates_per_epoch=42907,target_updates=1,checkpoints=[1],reward_processes_per_rank=2,engineering_only=True)
            path=ROOT/'configs'/group/(trial+'.json')
            if not path.exists():save(path,cfg)
            ident='b22_'+kind.lower()+'_BAL_path_DSW_v5';log=ROOT/'resources'/(ident+'.log')
            with log.open('x') as f:
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_train_v12.py'),'rank','--group',group,
                    '--trial',trial,'--scope','DSW_BAL_PATH_SINGLE_v5','--world','1','--target','1','--use-own-cold-cache-for-smoke'],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',COMPUTE_POOL_TASK=ident,PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT,check=True)
            run=ROOT/'runs'/group/trial/'DSW_BAL_PATH_SINGLE_v5/attempts'/ident
            end=read(run/'COMPLETE.json');exposure=json.loads((run/'rank00_EXPOSURE.jsonl').read_text().splitlines()[0]);hard=set(read(ROOT/'cold_start'/group/'hard_mining_v2/COMPLETE.json')['hard'])
            assert sum(i in hard for i in exposure['indices'])==1 and sum(exposure['valid'])==2
            assert end['completed_updates']==1 and end['ranks'][0]['frozen_modules_verified']
            trace=json.loads((run/'rank00_UPDATES.jsonl').read_text().splitlines()[0]);assert math.isfinite(trace['gradient']) and trace['gradient']>0
            rows.append(dict(group=group,source=ref(run/'COMPLETE.json'),one_actual_hard_one_actual_nonhard=True,original_public_IL=True))
            print('BAL_PATH_FRESH_UPDATE_DSW_PASS',group,flush=True)
        save(ROOT/'acceptance/BAL_PATH_ACTUAL_UPDATES_DSW_V5.json',dict(status='PASS_B22_BOTH_BAL_FRESH_LABELS_REAL_DSW_UPDATES',time=stamp(),rows=rows,
            single_GPU=True,global_batch_engineering_override=2,not_a_replacement_for_real16_gate=True))

if __name__=='__main__':main()
