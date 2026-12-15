"""One full, resident, single-node checkpoint evaluation, with two concurrent CPU scorer pools."""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
TASK=Path(__file__).resolve().parents[1]
SEL=TASK/'work/eval-data'
CODE=TASK/'code'
def run(group,epoch,ckpt,split,out,workers_per_card=4,smoke=False,seed=20261121,cases=None,device_limit=None):
    state=json.loads((ckpt/'trainer_state.json').read_text())
    expected = 3 if smoke else cases or {"TUNE": 17475, "TEST": 12146}[split]
    identity=dict(sample_count=expected,group=group,epoch=epoch,optimizer_step=state['global_step'],checkpoint=str(ckpt.resolve()),split=split,seed=seed,candidates=1,observation_sha=json.load((SEL/'index/accepted.json').open())[split]['sha256'])
    out.mkdir(parents=True,exist_ok=True)
    marker=out/'identity.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError(f'Conflicting evaluation identity {out}')
    if not marker.exists():marker.write_text(json.dumps(identity,indent=2))
    done=out/'accepted.json'
    if done.exists():return json.loads(done.read_text())
    cpus=sorted(os.sched_getaffinity(0));raw=os.environ.get('CUDA_VISIBLE_DEVICES');devices=raw.split(',') if raw else [str(i) for i in range(16)]
    if device_limit:
        devices = devices[:device_limit]
    ngpu=len(devices);n=ngpu*workers_per_card
    if ngpu!=16 and not smoke and not cases:raise RuntimeError(f'Expected 16 cards, got {devices}')
    score_cpus=2 if smoke else 32
    if len(cpus)<score_cpus+n:raise ValueError('Not enough allocated CPUs')
    children=[];start=time.time();last_read=0;overlap=False
    expected_blocks=(expected+31)//32
    score_inputs = SEL
    if cases:
        score_inputs = out / "inputs"
        (score_inputs / "index").mkdir(parents=True, exist_ok=True)
        (score_inputs / "runtime").mkdir(exist_ok=True)
        manifest = f"{split}-scoring.json"
        rows = json.loads((SEL / "index" / manifest).read_text())
        (score_inputs / "index" / manifest).write_text(json.dumps(rows[:cases]))
    metric_log=out/'execution.jsonl'
    def record_sample():
        nonlocal overlap
        counts={k:sum(1 for _ in (out/k).glob(ext)) for k,ext in [('pred','*.npz'),('v1','*.pkl'),('v2','*.pkl')]}
        overlap |= 0<counts['pred']<expected_blocks and (counts['v1']>0 or counts['v2']>0)
        util=None
        try:
            sample=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5)
            util=[int(v.strip()) for v in sample.splitlines() if v.strip()]
        except (OSError,ValueError,subprocess.SubprocessError):pass
        row=dict(time=time.time(),node=os.uname().nodename,blocks=counts,total_blocks=expected_blocks,device_util=util,
                 live_predictors=sum(c.poll() is None for name,c in children if name.startswith('predict-')),gpu_processes_per_card=workers_per_card,cpu_score_workers_per_version=score_cpus//2)
        with metric_log.open('a') as stream:stream.write(json.dumps(row)+'\n')
        tmp=out/'progress.tmp';tmp.write_text(json.dumps(row));tmp.replace(out/'progress.json')
    def launch(name,cmd,allowed,env):
        with (out/(name+'.log')).open('ab') as f:
            child=subprocess.Popen(['taskset','-c',','.join(map(str,allowed)),*map(str,cmd)],env=env,stdout=f,stderr=subprocess.STDOUT)
        children.append((name,child))
    try:
        for version in (1,2):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOOP_SCORE_INPUTS=str(score_inputs))
            launch(f'score-{version}',['/usr/local/bin/python3','-B',CODE/'score_loop.py',out,split,version,'--seed',seed,'--workers',score_cpus//2,*(['--smoke'] if smoke else [])],cpus[(version-1)*(score_cpus//2):version*(score_cpus//2)],env)
        gpu_cpus=cpus[score_cpus:]
        for rank in range(n):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank%ngpu])
            launch(f'predict-{rank:02}',[sys.executable,'-B',CODE/'predict.py',ckpt,out,split,group,'--seed',seed,'--rank',rank,'--world',n,*(['--cases', expected] if smoke or cases else []), *(['--check-inputs'] if smoke else [])],gpu_cpus[rank::n],env)
        while any(c.poll() is None for _,c in children):
            for name,c in children:
                if c.poll() not in (0,None):raise RuntimeError(f'{name} returned {c.returncode}; see {out}/{name}.log')
            if time.time()-last_read>=15:
                record_sample();last_read=time.time()
            time.sleep(2)
        if any(c.returncode!=0 for _,c in children):raise RuntimeError('Evaluation child failed')
    finally:
        for _,c in children:
            if c.poll() is None:
                import psutil
                try: children_of_process=psutil.Process(c.pid).children(recursive=True)
                except psutil.NoSuchProcess: children_of_process=[]
                c.terminate()
                for descendant in children_of_process:
                    try: descendant.terminate()
                    except psutil.NoSuchProcess: pass
        for _,c in children:
            try:c.wait(timeout=20)
            except subprocess.TimeoutExpired:c.kill();c.wait()
    record_sample()
    values={f'v{version}':json.loads((out/f'v{version}/accepted.json').read_text()) for version in (1,2)}
    if any(v['coverage']!=expected or v['seed']!=seed for v in values.values()):raise ValueError('Incomplete evaluator')
    rec=dict(identity=identity,**values,seconds=time.time()-start,observed_scoring_overlap=overlap,gpu_processes_per_card=workers_per_card,cpu_scorers_total=score_cpus)
    tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2));tmp.replace(done);return rec
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", type=int)
    parser.add_argument("half", type=int)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("split", choices=("TUNE", "TEST"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers-per-card", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cases", type=int)
    parser.add_argument("--device-limit", type=int)
    args = parser.parse_args()
    if args.seed not in (20261121,20261122,20261123) or (args.split=="TUNE" and args.seed!=20261121):
        parser.error("Unexpected evaluation seed")
    output = args.out or TASK / "evaluations" / f"g{args.group}" / f"half-{args.half:03}" / args.split / f"seed-{args.seed}"
    print(run(args.group, args.half / 2, args.ckpt, args.split, output, args.workers_per_card, args.smoke, args.seed, args.cases, args.device_limit))
