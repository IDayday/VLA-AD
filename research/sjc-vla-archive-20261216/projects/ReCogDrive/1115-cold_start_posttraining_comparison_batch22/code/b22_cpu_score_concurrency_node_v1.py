"""Actual CPU score throughput 8 vs13, leaving CPU room beside 160-core GPU tasks."""
from b22_common_v1 import *
import concurrent.futures,multiprocessing,collections,resource

def init_worker(barrier):
    from b22_v2_cpu_v1 import initialize
    initialize();barrier.wait(timeout=300)

def main():
    import numpy as np
    from b22_v2_cpu_v1 import initialize,simulate_job,aggregate
    initialize();meta=read(ROOT/'manifests/DATA_V2.json');neighbors=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors']
    source=ROOT/'evaluation/B22-SFT-NAT/LR1_U00001341_PANEL/COMPLETE.json';p=read(source);data=np.load(p['artifact']['path']);mapping={int(i):j for j,i in enumerate(data['indices'])}
    logs=collections.OrderedDict()
    for i in data['indices']:logs.setdefault(meta['rows'][int(i)]['session'],[]).append(int(i))
    ids=[]
    for values in logs.values():
        ids.extend(values)
        if len(ids)>=256:break
    assert all(neighbors[i]['previous'] is None or neighbors[i]['previous'] in ids for i in ids)
    jobs=[dict(row=meta['rows'][i],trajectories=data['trajectories'][mapping[i]]) for i in ids];rows=[];score_reference=None;state_reference=None
    for workers in [8,13]:
        ctx=multiprocessing.get_context('spawn');barrier=ctx.Barrier(workers+1);begin=time.monotonic()
        with concurrent.futures.ProcessPoolExecutor(workers,mp_context=ctx,initializer=init_worker,initargs=(barrier,)) as pool:
            progress(len(rows),2,'b22_CPU_score_coexistence')
            warm=[pool.submit(simulate_job,jobs[j%len(jobs)]) for j in range(workers)]
            barrier.wait(timeout=300);initialization=time.monotonic()-begin
            for f in warm:f.result()
            start=time.monotonic();values=list(pool.map(simulate_job,jobs,chunksize=1));steady=time.monotonic()-start
        assert [r['index'] for r in values]==ids
        per_noise=[]
        for noise in range(5):per_noise.append(aggregate({r['index']:r['records'][noise] for r in values},neighbors,ids))
        scores=np.asarray(per_noise).T
        if score_reference is None:score_reference=scores;state_reference=[r['records'][0]['ego_simulated_states'] for r in values]
        else:
            assert np.array_equal(score_reference,scores)
            assert all(np.array_equal(a,r['records'][0]['ego_simulated_states']) for a,r in zip(state_reference,values))
        rows.append(dict(workers=workers,actual_allocated_CPUs=len(os.sched_getaffinity(0)),scenes=len(ids),noises=5,
            initialization_seconds=initialization,steady_seconds=steady,total_wall_seconds=time.monotonic()-begin,
            scenes_per_second=len(ids)/steady,actual_simulation_CPU_seconds=sum(r['CPU_seconds'] for r in values),
            full_TUNE_wall_estimate_seconds=initialization+steady/len(ids)*17475,warm_extra_cases=workers))
        print('B22_CPU_SCORE_CONCURRENCY_MEASURED',workers,steady,flush=True)
    choice=min(rows,key=lambda r:r['full_TUNE_wall_estimate_seconds'])['workers']
    save(ROOT/'acceptance/CPU_SCORE_CONCURRENCY_NODE_V1.json',dict(status='PASS_B22_CPU_SCORE_NODE_PARALLELISM_EXACT_RESULTS',time=stamp(),rows=rows,
        selected_workers=choice,requested_CPUs=choice+1,CPU_node_task=os.getenv('COMPUTE_POOL_TASK'),maximum_score_difference=0.,same_simulated_states=True,
        prediction=ref(source),whole_log_cases=ids,no_GPU_compute=True,not_a_full_node_performance_measurement=True,
        future_real16_node_inference_and_CPU_coexistence_needs_phase_acceptance=True))
    print('B22_CPU_SCORE_CONCURRENCY_SELECTED',choice,flush=True)

if __name__=='__main__':main()
