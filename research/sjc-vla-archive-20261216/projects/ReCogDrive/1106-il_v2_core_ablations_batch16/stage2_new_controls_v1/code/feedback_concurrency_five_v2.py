"""One further bounded ratio: five inference streams and two CPU scorers per stream."""
from s215_common_v1 import *
import fcntl,re,subprocess
def main():
    import numpy as np
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);original=ROOT/'code/utilization_feedback_worker_v1.py';s=original.read_text()
        old='conditional_scores_not_joint_policy=True';assert s.count(old)==1
        s=s.replace(old,'conditional_scores_not_joint_policy=True,engineering_only=True,utilization_benchmark=True')
        worker=ROOT/'code/utilization_feedback_worker_v2.py';assert not worker.exists();worker.write_text(s);compile(s,str(worker),'exec')
        cpus=sorted(os.sched_getaffinity(0))[:10];os.sched_setaffinity(0,cpus)
        label='GPU5_SCORER2';control=ROOT/'utilization_concurrency_v1'/label/'control';control.mkdir(parents=True,exist_ok=False)
        library=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0];jobs=[]
        try:
            for rank in range(5):
                log=(control/f'rank{rank:02d}.log').open('x')
                env=dict(os.environ,B16_LIBRARY_PATH=library,PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]),
                    CUDA_VISIBLE_DEVICES='0',BENCH_MODE=label,BENCH_SCORE_WORKERS='2',BENCH_CONTROL=str(control),PYTHONDONTWRITEBYTECODE='1')
                jobs.append((subprocess.Popen([sys.executable,'-u','-B',str(worker),'--scope','formal','--rank',str(rank),'--world','5'],env=env,stdout=log,stderr=subprocess.STDOUT),log))
            while sum((control/f'READY_{rank:02d}.json').exists() for rank in range(5))<5:
                assert all(p.poll() is None for p,_ in jobs),[p.poll() for p,_ in jobs];time.sleep(1)
            start=time.monotonic();save(control/'START.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            while any(p.poll() is None for p,_ in jobs):
                assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs];time.sleep(1)
            assert all(p.returncode==0 for p,_ in jobs);elapsed=time.monotonic()-start
            print('DSW_WHOLE_PIPELINE_CONCURRENCY_COMPLETE',label,24/elapsed,flush=True)
        finally:
            for p,_ in jobs:
                if p.poll() is None:p.terminate()
            for p,log in jobs:
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                log.close()
        text=(ROOT/'FEEDBACK_CONCURRENCY_DSW_V1.log').read_text()
        speeds=dict((name,float(value)) for name,value in re.findall(r'DSW_WHOLE_PIPELINE_CONCURRENCY_COMPLETE (GPU[46]_SCORER[12]) ([0-9.e+-]+)',text))
        assert set(speeds)=={'GPU4_SCORER2','GPU6_SCORER1'};speeds[label]=24/elapsed
        physical=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path']);checks=[];folder=ROOT/'utilization_concurrency_v1'
        for index in read(ROOT/'resources/UTILIZATION_BENCH_PANEL_V1.json')['indices']:
            token=physical['cases'][index]['token'];arrays=[]
            for mode in ['GPU4_SCORER2','GPU6_SCORER1','GPU5_SCORER2']:
                p=folder/mode/'K32/formal/cases'/token/'COMPLETE.json';d=read(p);assert Path(p).resolve().is_relative_to(folder.resolve())
                assert ref(d['arrays']['path'])==d['arrays'];arrays.append(np.load(d['arrays']['path']))
            for key in arrays[0].files:
                assert np.array_equal(arrays[0][key],arrays[1][key]) and np.array_equal(arrays[0][key],arrays[2][key]),(index,key)
            checks.append(dict(index=index,all_three_complete_raw_arrays_equal=True))
        rows=[]
        for mode,c,sc in [('GPU4_SCORER2',4,2),('GPU6_SCORER1',6,1),('GPU5_SCORER2',5,2)]:
            rows.append(dict(mode=mode,inference_per_GPU=c,scorers_per_inference=sc,scenes=24,scenes_per_second=speeds[mode],seconds=24/speeds[mode]))
        save(ROOT/'resources/FEEDBACK_CONCURRENCY_DSW_REVIEW_V2.json',dict(status='PASS_THREE_BOUNDED_PIPELINE_CONCURRENCIES_EXACT_OUTPUT_PARITY',
            rows=rows,checks=checks,speedup_5_over_4=speeds['GPU5_SCORER2']/speeds['GPU4_SCORER2'],
            speedup_6_over_4=speeds['GPU6_SCORER1']/speeds['GPU4_SCORER2'],
            source=ref(worker),original_baseline_source=ref(original),CPU_affinity=cpus,engineering_only=True,
            original_acceptance_flag_KeyError_preserved_and_corrected_by_explicit_outer_engineering_scope=True,
            actual16_validation_still_required=True))
        print('THREE_WHOLE_PIPELINE_RATIOS_SCIENTIFICALLY_ACCEPTED',speeds,flush=True)
if __name__=='__main__':main()
