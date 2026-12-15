"""Bounded full-node 4/2 and 6/1 comparison, using immutable scalar candidate kernels."""
from s215_common_v1 import *
import argparse,subprocess
OUT=ROOT/'utilization_concurrency16_v1'
def prepare():
    gate=read(ROOT/'resources/FEEDBACK_CONCURRENCY_DSW_ACCEPTANCE_V1.json')
    assert gate['status']=='PASS_DSW_WHOLE_PIPELINE_CONCURRENCY_AND_OUTPUT_PARITY'
    assert gate['speedup_6_over_4']>1.05,'Do not spend a formal node on an unpromising DSW optimization'
    source=Path(gate['source']['path']);assert ref(source)==gate['source'];s=source.read_text()
    old="BASE=TASKROOT/'stage2_new_controls_v1/utilization_concurrency_v1'/os.environ['BENCH_MODE']"
    assert s.count(old)==1;s=s.replace(old,"BASE=TASKROOT/'stage2_new_controls_v1/utilization_concurrency16_v1'/os.environ['BENCH_MODE']")
    old="read(TASKROOT/'stage2_new_controls_v1/resources/UTILIZATION_BENCH_PANEL_V1.json')['indices']"
    assert s.count(old)==1;s=s.replace(old,"read(os.environ['BENCH_PANEL'])['indices']")
    target=ROOT/'code/utilization_feedback_worker_16_v1.py';assert not target.exists();compile(s,str(target),'exec');target.write_text(s)
    physical=read(B16/'resources/PHYSICAL_INPUTS.json');d=read(physical['cases']['path'])
    ids=sorted(range(115434),key=lambda i:hashlib.sha256(('resource-only-20261108|'+d['cases'][i]['token']).encode()).hexdigest())[:192]
    save(OUT/'PANEL.json',dict(status='FROZEN_ENGINEERING_ONLY_NATURAL_HASH_PANEL',indices=ids,
        cases=192,scoring_not_used_for_selection=True,source=ref(physical['cases']['path'])))
    save(OUT/'PREPARATION.json',dict(status='READY_ACTUAL16_64_VS_96_INFERENCE_COMPARISON',DSW=ref(ROOT/'resources/FEEDBACK_CONCURRENCY_DSW_ACCEPTANCE_V1.json'),
        worker=ref(target),panel=ref(OUT/'PANEL.json'),keep_inflight_and_existing_queue_definitions=True))
    print('FEEDBACK_CONCURRENCY_ACTUAL16_PREPARED',flush=True)

def launch():
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    proof=read(OUT/'PREPARATION.json');worker=proof['worker']['path'];assert ref(worker)==proof['worker']
    library=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0];rows=[]
    for per_gpu,scorers in [(4,2),(6,1)]:
        count=16*per_gpu;label=f'GPU{count}_SCORER{scorers}';control=OUT/label/'control';control.mkdir(parents=True,exist_ok=False);jobs=[]
        try:
            for rank in range(count):
                log=(control/f'rank{rank:03d}.log').open('x');device=devices[rank%16]
                env=dict(os.environ,B16_LIBRARY_PATH=library,PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]),
                    CUDA_VISIBLE_DEVICES=device,K32_PHYSICAL_DEVICE=device,BENCH_MODE=label,BENCH_SCORE_WORKERS=str(scorers),
                    BENCH_PANEL=str(OUT/'PANEL.json'),BENCH_CONTROL=str(control),PYTHONDONTWRITEBYTECODE='1')
                args=[sys.executable,'-u','-B',worker,'--scope','formal','--rank',str(rank),'--world',str(count)]
                jobs.append((subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT),log))
            while sum((control/f'READY_{rank:02d}.json').exists() for rank in range(count))<count:
                assert all(p.poll() is None for p,_ in jobs),[p.poll() for p,_ in jobs];time.sleep(2)
            start=time.monotonic();save(control/'START.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            while any(p.poll() is None for p,_ in jobs):
                assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs]
                progress(sum(p.poll()==0 for p,_ in jobs),count,'resource_probe_'+label);time.sleep(2)
            assert all(p.returncode==0 for p,_ in jobs);seconds=time.monotonic()-start
            rows.append(dict(inference_per_GPU=per_gpu,inference_processes=count,score_processes_per_inference=scorers,
                scenes=192,steady_seconds=seconds,scenes_per_second=192/seconds))
            print('ACTUAL16_WHOLE_FEEDBACK_THROUGHPUT',label,rows[-1]['scenes_per_second'],flush=True)
        finally:
            for p,_ in jobs:
                if p.poll() is None:p.terminate()
            for p,log in jobs:
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                log.close()
    save(OUT/'GPU_COMPLETE.json',dict(status='COMPLETE_RESOURCE_ENGINEERING_16_GPU_COMPARISON',rows=rows,
        speedup_6_over_4=rows[0]['steady_seconds']/rows[1]['steady_seconds'],
        no_final_correctness_claim_before_CPU_acceptance=True,original_G_scalar_sampling=True))

def accept():
    import numpy as np
    proof=read(OUT/'GPU_COMPLETE.json');physical=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path']);checks=[]
    for index in read(OUT/'PANEL.json')['indices']:
        token=physical['cases'][index]['token'];values=[]
        for mode in ['GPU64_SCORER2','GPU96_SCORER1']:
            path=OUT/mode/'K32/formal/cases'/token/'COMPLETE.json';d=read(path);assert d['engineering_only'];values.append(np.load(d['arrays']['path']))
        for key in values[0].files:
            a,b=values[0][key],values[1][key];assert np.array_equal(a,b),(index,key)
        checks.append(dict(index=index,all_raw_trajectories_states_and_scores_equal=True))
        if len(checks)%32==0:progress(len(checks),192,'resource_probe_independent_numerical_acceptance')
    save(OUT/'ACCEPTANCE.json',dict(status='PASS_RESOURCE_CONCURRENCY_ACTUAL16_FULL_OUTPUT_EQUIVALENCE',
        measurements=proof,checks=checks,adopt_for_future_new_scalar_feedback=proof['speedup_6_over_4']>1.05,
        no_training_stacking=True,no_submitted_or_running_task_altered=True,
        existing_immutable_queue_workflows_remain_original_parallelism=True,
        adaptation_scope='new scalar G feedback workloads only; raw VLM encoding and training require separate justification'))
    print('RESOURCE_CONCURRENCY_ACTUAL16_SCIENTIFICALLY_ACCEPTED',proof['speedup_6_over_4'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','launch','accept']);a=p.parse_args();globals()[a.action]()
