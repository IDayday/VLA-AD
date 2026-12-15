"""Single DSW card; sequential domains and exact fixture identity before DLC."""
from s215_common_v1 import *
import fcntl,subprocess
if __name__=='__main__':
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);records=[]
        for domain in ['enterprise','SimScale']:
            path=ROOT/f'SYNTHETIC_GENERATION_{domain}_DSW_V1.log'
            with path.open('x') as f:
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/synthetic_generation_v1.py'),
                    'worker','--domain',domain,'--scope','DSW'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),
                    stdout=f,stderr=subprocess.STDOUT,check=True)
            record=ROOT/'synthetic_generation_v1/DSW'/domain/'workers/rank000.json';d=read(record)
            assert d['scenes']==1 and len(d['fixture_comparisons'])==1
            assert d['identity']['all_action_head_tensors_exact']
            records.append(ref(record));print('SYNTHETIC_PRODUCTION_GENERATION_DSW_PASS',domain,flush=True)
        save(ROOT/'resources/SYNTHETIC_GENERATION_DSW_ACCEPTANCE_V1.json',dict(
            status='PASS_BOTH_DOMAINS_PRODUCTION_CURRENT_IL_GENERATION_SINGLE_CARD',rows=records,
            source=ref(ROOT/'code/synthetic_generation_v1.py'),no_old_RL_hidden_or_label=True,
            formal_generation_not_yet_run=True))
