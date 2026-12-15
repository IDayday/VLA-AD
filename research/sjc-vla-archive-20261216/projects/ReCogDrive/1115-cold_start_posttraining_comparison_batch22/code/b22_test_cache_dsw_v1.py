from b22_common_v1 import *
import fcntl,subprocess

def main():
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    group='B22-SFT-NAT';log=ROOT/'resources/TEST_CACHE_DSW_WORKER_V1.log'
    with log.open('x') as f:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_test_cache_v1.py'),'worker','--group',group,'--scope','DSW_TEST_v1'],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B22_PHYSICAL_DEVICE='DSW0'),stdout=f,stderr=subprocess.STDOUT,check=True)
    import numpy as np
    folder=ROOT/'cold_start'/group/'DSW_TEST_v1/rank000';receipt=read(folder/'COMPLETE.json');assert receipt['scenes']==2
    assert set(receipt['arrays'])=={'z','mask','aux'}
    for name in ['z','aux']:assert np.isfinite(np.load(receipt['arrays'][name],mmap_mode='r')).all()
    save(ROOT/'acceptance/TEST_CACHE_DSW_V1.json',dict(status='PASS_B22_RAW_TEST_CACHE_WRITER_DSW',time=stamp(),
        engineering_only=True,no_updated_policy_TEST_score_observed=True,no_GT_or_Base_mining=True,source=ref(folder/'COMPLETE.json')))

if __name__=='__main__':main()
