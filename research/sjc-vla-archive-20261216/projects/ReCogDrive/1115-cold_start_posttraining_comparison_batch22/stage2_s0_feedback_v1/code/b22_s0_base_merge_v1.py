"""Freeze newly simulated S0 neighbor contexts, failures and TRAIN-only metadata."""
from b21_common_v1 import *
import concurrent.futures,pickle,resource


def main():
    from b21_native_setup_v1 import native_setup
    native_setup('S0_Base_merge','v2')
    import b13_v2_fast_score as fast
    import b13_v2_metric as metric
    import numpy as np
    fast.initialize();start=time.perf_counter();cpu=time.process_time()
    data=read(NV/'resources/DATA.json');ids=data['indices']['TRAIN']
    old=W/'1113-minimal_repair_workflow_cost_batch21';physical=read(old/'resources/PHYSICAL_INPUTS_V1.json')
    manifest=read(physical['cases']['path']);cases=manifest['cases'];root=ROOT/'shared_prefix/Base_S0/formal'
    parts=[read(root/'shards'/f'shard{s:03d}/COMPLETE.json') for s in range(4)]
    assert sorted(i for p in parts for i in p['indices'])==sorted(ids) and sum(p['actual_new_pdm_calls'] for p in parts)==len(ids)
    def load(i):
        p=root/'TRAIN'/cases[i]['token']/'COMPLETE.json';d=read(p)
        assert d['index']==i and d['noises']==1 and d['actual_pdm_score_calls']==1
        with Path(d['raw']['path']).open('rb') as f:r=pickle.load(f)
        assert len(r)==1 and np.isfinite(r[0]['ego_simulated_states']).all()
        return i,r[0]
    with concurrent.futures.ThreadPoolExecutor(16) as pool:records=dict(pool.map(load,ids))
    failures=[];maximum=0.;own_values=[]
    by_token={cases[i]['token']:records[i] for i in ids}
    for number,i in enumerate(ids):
        c=cases[i];r=records[i];previous=by_token[c['previous']] if c.get('previous') else None
        own=metric.final(r,metric.ec(r,previous) if previous else float('nan'))
        error=abs(own-c['base_own'][0]);maximum=max(maximum,error)
        assert error<1e-8,(i,error)
        c['base_own']=[own];c['base_feedback_noise_indices']=[0];own_values.append(own)
        if own<70:failures.append(i)
        if number%4096==0:progress(number,len(ids),'B22_S0_Base_incoming_EC')
    assert len(failures)==3926,('G1_S0_failure_cohort_changed',len(failures))
    case_path=ROOT/'manifests/CASES_S0_V1.json'
    save(case_path,dict(manifest,status='PASS_B22_S0_TRAIN_BASE_AND_FIXED_NEIGHBORS',time=stamp(),
        cases=cases,only_TRAIN_Base_S0_replaced=True,TRAIN_feedback_noise_indices=[0],
        original_CASES=physical['cases'],new_Base_S0_root=str(root)))
    save(root/'COMPLETE.json',dict(status='PASS_B22_S0_FULL_BASE_AND_FIXED_NEIGHBOR_CONTEXT',time=stamp(),
        scenes=len(ids),noises=1,actual_pdm_score_calls=sum(p['actual_new_pdm_calls'] for p in parts),
        fixed_original_IL_S0_neighbors=True,conditional_TRAIN_Base_mean=float(np.mean(own_values)),
        failures_ePDMS_lt70=failures,maximum_original_G1_Base_S0_error=maximum,
        new_cases=ref(case_path),source_original_case_manifest=physical['cases'],
        wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        shard_receipts=[ref(root/'shards'/f'shard{s:03d}/COMPLETE.json') for s in range(4)]))
    print('B22_S0_BASE_FULL_AND_3926_FAILURES_FROZEN',maximum,flush=True)


if __name__=='__main__':main()
