"""Exercise one committed-prefix resume on DSW; no policy scores or TEST model selection."""
from b22_common_v1 import *
import fcntl,subprocess

def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import numpy as np
        original=ROOT/'cold_start/B22-SFT-NAT/DSW_TEST_v1/rank000/COMPLETE.json';record=read(original)
        folder=ROOT/'cold_start/B22-SFT-NAT/DSW_TEST_RESUME_v2/rank000';folder.mkdir(parents=True,exist_ok=False)
        for name,path in record['arrays'].items():
            values=np.load(path,mmap_mode='r');out=np.lib.format.open_memmap(folder/(name+'.npy'),mode='w+',dtype=values.dtype,shape=values.shape)
            out[0]=values[0];out[1]=0;out.flush()
        save(folder/'COMMITTED.json',dict(rows=1,indices_prefix=record['indices'][:1],engineering_partial_prefix=True,time=stamp()))
        log=ROOT/'resources/TEST_CACHE_RESUME_DSW_V2.log'
        with log.open('x') as f:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_test_cache_v2.py'),'worker','--group','B22-SFT-NAT',
                '--scope','DSW_TEST_RESUME_v2'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B22_PHYSICAL_DEVICE='DSW0'),stdout=f,stderr=subprocess.STDOUT,check=True)
        got=read(folder/'COMPLETE.json');assert got['resumed_committed_rows']==1 and got['scenes']==2
        for name,path in got['arrays'].items():assert np.array_equal(np.load(path),np.load(record['arrays'][name])),name
        assert len(got['raw_case_records'])==1 and got['no_GT_Base_scores_hard_labels_or_updated_policy_predictions']
        save(ROOT/'acceptance/TEST_CACHE_RESUME_DSW_V2.json',dict(status='PASS_B22_RAW_TEST_CACHE_COMMITTED_RESUME_DSW',time=stamp(),
            source=ref(folder/'COMPLETE.json'),reference=ref(original),initial_committed_rows=1,only_one_new_prefix_call=True,
            restored_arrays_bitwise_identical=True,no_updated_policy_TEST_score_observed=True,engineering_only=True))
        print('B22_RAW_TEST_COMMITTED_RESUME_DSW_PASS',flush=True)

if __name__=='__main__':main()
