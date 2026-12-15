"""Complete official TRAIN Base aggregation and failure-cohort re-identification."""
from b21_native_setup_v1 import *
import concurrent.futures,pickle,resource


def main():
    native_setup('Base_full_aggregate','v2')
    import numpy as np,pandas as pd
    from nv2_common import sampling
    from nv2_fast_ec import aggregate
    from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping,compute_final_scores
    start=time.perf_counter();cpu=time.process_time();meta=read(NV/'resources/DATA.json');ids=meta['indices']['TRAIN']
    root=ROOT/'shared_prefix/Base_scoring_v1';assert read(root/'COMPLETE.json')['scenes']==85813
    def load(index):
        token=meta['rows'][index]['token'];proof=read(root/'TRAIN'/token/'COMPLETE.json')
        raw=pickle.loads(Path(proof['raw']['path']).read_bytes());assert len(raw)==5
        return [dict(record,index=index,noise=noise) for noise,record in enumerate(raw)]
    with concurrent.futures.ThreadPoolExecutor(32) as pool:rows=list(pool.map(load,ids))
    frame=pd.DataFrame([record for row in rows for record in row]);values=[];sources=[]
    folder=ROOT/'shared_prefix/Base_scoring_aggregate_v1';folder.mkdir(parents=True,exist_ok=False)
    for noise in range(5):
        raw=frame[frame.noise==noise].copy();assert len(raw)==85813
        final=compute_final_scores(aggregate(infer_start_adjacent_mapping(raw),raw,sampling())).sort_values('index')
        assert final['index'].tolist()==sorted(ids) and np.isfinite(final.score).all()
        path=folder/f'S{noise}.csv';final.to_csv(path,index=False);sources.append(ref(path));values.append(final.score.to_numpy()*100)
    cost=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,GPU_count=0)
    audit_start=time.perf_counter();scores=np.asarray(values).T;order=np.asarray(sorted(ids))
    previous=read(NV/'il_baseline/summary/TRAIN/COMPLETE.json');maximum=0.
    for noise in range(5):
        source=next(row for row in previous['rows'] if row['noise']==noise)
        old=pd.read_csv(source['CSV']['path'],float_precision='round_trip').sort_values('index')
        assert np.array_equal(old['index'],order)
        error=float(abs(old['score'].to_numpy()*100-scores[:,noise]).max());assert error<1e-8,(noise,error);maximum=max(maximum,error)
    failures=order[scores[:,0]<70];declared=read(B13/'stage4_v2/pairs/CASES.json')['cases']
    assert sorted(failures.tolist())==sorted(row['global_index'] for row in declared) and len(failures)==3926
    from b21_pair_worker_v1 import artifact
    packed=artifact(folder/'SCORES.npz',indices=order,scores=scores,failed_S0=failures)
    save(folder/'COMPLETE.json',dict(status='PASS_B21_OFFICIAL_BASE_FULL_TRAIN_AND_EXACT_3926_FAILURES',time=stamp(),
        scenes=85813,noises=5,ePDMS=float(scores.mean()),per_noise=scores.mean(0).tolist(),
        artifact=packed,CSVs=sources,failures=3926,maximum_previous_score_error=maximum,
        population='TRAIN',exact_actual_joint_EC=True,cost=cost,
        verification_wall_seconds=time.perf_counter()-audit_start,whole_job_wall_seconds=time.perf_counter()-start,
        no_TUNE_or_TEST_labels_used=True,preliminary_failure_list_was_reused_only_after_identity_checks=True))
    print('B21_BASE_FULL_OFFICIAL_TRAIN_AND_FAILURES_CONFIRMED',float(scores.mean()),len(failures),flush=True)


if __name__=='__main__':main()
