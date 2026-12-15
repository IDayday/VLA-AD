"""One DSW card / ten CPU cores: whole G5 + official scoring pipeline 4/2 versus 6/1."""
from s215_common_v1 import *
import fcntl,subprocess
def prepare():
    source=B16/'frozen/feedback_v1/b16_feedback_worker.py';text=source.read_text()
    old="BASE=TASKROOT/'feedback'/LIBRARY['branch']/LIBRARY['variant']"
    assert text.count(old)==1
    text=text.replace(old,"BASE=TASKROOT/'stage2_new_controls_v1/utilization_concurrency_v1'/os.environ['BENCH_MODE']")
    start=text.index(" if a.scope=='test16':");end=text.index(" indices=indices[a.rank::a.world]",start)
    text=text[:start]+" indices=read(TASKROOT/'stage2_new_controls_v1/resources/UTILIZATION_BENCH_PANEL_V1.json')['indices']\n"+text[end:]
    text=text.replace('ProcessPoolExecutor(2,','ProcessPoolExecutor(int(os.environ[\'BENCH_SCORE_WORKERS\']),')
    text=text.replace('Base_feedback_reused=True)','Base_feedback_reused=True,engineering_only=True,utilization_benchmark=True)')
    needle='  for j,i in enumerate(indices):'
    assert text.count(needle)==1
    warm='''  assert indices
  first=cases[indices[0]];data=inputs.one(indices[0]);zz=torch.tensor(data['z'],device='cuda')[None];aa=torch.tensor(data['aux'],device='cuda')[None]
  with torch.no_grad():sample_chain(model,zz,aa,first['token'],noise=0)
  warmups=[scorer.submit(score_bundle,dict(case=first,records=[])) for _ in range(int(os.environ['BENCH_SCORE_WORKERS']))]
  for f in warmups:f.result()
  ready=Path(os.environ['BENCH_CONTROL']);ready.mkdir(parents=True,exist_ok=True)
  atomic(ready/f'READY_{a.rank:02d}.json',dict(rank=a.rank,scenes=len(indices)),True)
  while not (ready/'START.json').exists():time.sleep(.1)
  for j,i in enumerate(indices):'''
    text=text.replace(needle,warm)
    target=ROOT/'code/utilization_feedback_worker_v1.py';assert not target.exists();compile(text,str(target),'exec');target.write_text(text)
    physical=read(B16/'resources/PHYSICAL_INPUTS.json');meta=read(physical['cases']['path'])
    indices=meta['teacher32'][:24];assert len(indices)==len(set(indices))==24
    save(ROOT/'resources/UTILIZATION_BENCH_PANEL_V1.json',dict(status='ENGINEERING_ONLY_FIXED_24_CASE_PANEL',indices=indices,
        source=ref(physical['cases']['path']),no_model_selection=True))
    return target
def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);worker=prepare();cpus=sorted(os.sched_getaffinity(0))[:10];os.sched_setaffinity(0,cpus)
        library=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'][0];rows=[]
        for count,scorers in [(4,2),(6,1)]:
            label=f'GPU{count}_SCORER{scorers}';control=ROOT/'utilization_concurrency_v1'/label/'control';control.mkdir(parents=True,exist_ok=False)
            jobs=[];start=None
            try:
                for rank in range(count):
                    log=(control/f'rank{rank:02d}.log').open('x')
                    env=dict(os.environ,B16_LIBRARY_PATH=library,PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]),
                        CUDA_VISIBLE_DEVICES='0',BENCH_MODE=label,BENCH_SCORE_WORKERS=str(scorers),BENCH_CONTROL=str(control),PYTHONDONTWRITEBYTECODE='1')
                    cmd=[sys.executable,'-u','-B',str(worker),'--scope','formal','--rank',str(rank),'--world',str(count)]
                    jobs.append((subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log))
                while sum((control/f'READY_{rank:02d}.json').exists() for rank in range(count))<count:
                    assert all(p.poll() is None for p,_ in jobs),[p.poll() for p,_ in jobs];time.sleep(1)
                start=time.monotonic();save(control/'START.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                while any(p.poll() is None for p,_ in jobs):
                    assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs];time.sleep(1)
                assert all(p.returncode==0 for p,_ in jobs);elapsed=time.monotonic()-start
                rows.append(dict(GPU_inference_processes=count,CPU_score_processes_per_inference=scorers,
                    cases=24,steady_pipeline_seconds=elapsed,cases_per_second=24/elapsed,CPU_core_affinity=cpus))
                print('DSW_WHOLE_PIPELINE_CONCURRENCY_COMPLETE',label,rows[-1]['cases_per_second'],flush=True)
            finally:
                for p,_ in jobs:
                    if p.poll() is None:p.terminate()
                for p,log in jobs:
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    log.close()
        import numpy as np
        checks=[];root=ROOT/'utilization_concurrency_v1';cases=read(ROOT/'resources/UTILIZATION_BENCH_PANEL_V1.json')['indices']
        physical=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])
        for index in cases:
            token=physical['cases'][index]['token'];artifacts=[]
            for mode in ['GPU4_SCORER2','GPU6_SCORER1']:
                p=root/mode/'K32/formal/cases'/token/'COMPLETE.json';d=read(p);assert d['engineering_only'];artifacts.append(np.load(d['arrays']['path']))
            for key in artifacts[0].files:
                x,y=artifacts[0][key],artifacts[1][key];assert np.array_equal(x,y),(index,key)
            checks.append(dict(index=index,all_trajectory_state_label_arrays_equal=True))
        save(ROOT/'resources/FEEDBACK_CONCURRENCY_DSW_ACCEPTANCE_V1.json',dict(status='PASS_DSW_WHOLE_PIPELINE_CONCURRENCY_AND_OUTPUT_PARITY',
            rows=rows,speedup_6_over_4=rows[0]['steady_pipeline_seconds']/rows[1]['steady_pipeline_seconds'],
            checks=checks,source=ref(worker),original_frozen_worker=ref(B16/'frozen/feedback_v1/b16_feedback_worker.py'),
            engineering_only=True,actual16_whole_node_validation_still_required=True,
            no_queued_or_inflight_task_changed=True,no_training_process_stacking=True))
if __name__=='__main__':main()
