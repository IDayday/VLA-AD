"""CPU-only original-v2 simulation multiprocessing serialization smoke."""
from b22_common_v1 import *
import concurrent.futures,multiprocessing

def main():
    import numpy as np
    from b22_v2_cpu_v1 import initialize,simulate_job,final
    group='B22-SFT-BAL';meta=read(ROOT/'manifests/DATA_V2.json')
    prefix=read(ROOT/'cold_start'/group/'formal/COMPLETE.json');mapping=np.load(prefix['mapping']['path'])
    jobs=[]
    for i in meta['indices']['TRAIN'][:2]:
        rank,offset=map(int,mapping[i]);receipt=read(prefix['rank_receipts'][rank]);a=np.load(receipt['arrays']['Base_S0'],mmap_mode='r')
        jobs.append(dict(row=meta['rows'][i],trajectories=[np.array(a[offset],copy=True)]))
    initialize()
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        result=list(pool.map(simulate_job,jobs))
    scores=[final(r['records'][0],float('nan')) for r in result];assert np.isfinite(scores).all()
    save(ROOT/'acceptance/CPU_RAW_RECORD_ROUNDTRIP_DSW_V1.json',dict(status='PASS_B22_CPU_V2_RECORD_MULTIPROCESS_ROUNDTRIP',time=stamp(),
         cases=len(result),single_case_no_EC_scores_engineering_only=scores,parent_initialized_v2_before_unpickle=True,
         original_group_cold_cache_reused=True,no_GPU_inference_repeated=True))
    print('B22_CPU_V2_RECORD_ROUNDTRIP_PASS',scores,flush=True)

if __name__=='__main__':main()
