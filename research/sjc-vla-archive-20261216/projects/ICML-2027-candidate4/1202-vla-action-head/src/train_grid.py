"""Run independent, declared optimization trials on the granted worker devices."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def args_for(recipe):
    argv=[]
    for k,v in recipe.items():
        if k=='name':continue
        flag='--'+k.replace('_','-')
        if isinstance(v,bool):
            if v:argv.append(flag)
        else:argv.extend([flag,str(v)])
    return argv


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--devices',type=int,default=16);args=p.parse_args()
    design=json.loads(args.config.read_text()); trials=design['trials'];common=design['common']
    visible=os.getenv('CUDA_VISIBLE_DEVICES','').split(',');visible=visible if visible!=[''] else list(map(str,range(args.devices)))
    if len(visible)!=args.devices or len(trials)>args.devices:raise ValueError('Declared trial grid exceeds current device roster')
    if len({t['name'] for t in trials})!=len(trials):raise ValueError('Duplicate trial name')
    args.output.mkdir(parents=True,exist_ok=True)
    logdir=args.output/'logs';logdir.mkdir(exist_ok=True)
    def run(item):
        rank,trial=item;name=trial['name'];out=args.output/name;env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible[rank],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        recipe={**common,**trial,'output':out};cmd=[sys.executable,'-u','-B',str(Path(__file__).parent/'train_direct.py'),*args_for(recipe)]
        with (logdir/(name+'.log')).open('x') as stream:
            subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if not (out/'complete.json').is_file():raise ValueError(f'Incomplete trial {name}')
        return name
    start=time.time();finished=[];failures=[]
    with ThreadPoolExecutor(len(trials)) as ex:
        jobs={ex.submit(run,item):item[1]['name'] for item in enumerate(trials)}
        for task in as_completed(jobs):
            try:finished.append(task.result())
            except Exception as err:failures.append([jobs[task],str(err)])
            print(f'Completed {len(finished)} of {len(trials)}. Failed {failures}',flush=True)
    record=dict(complete=finished,failures=failures,elapsed_s=time.time()-start,roster=visible)
    (args.output/'receipt.json').write_text(json.dumps(record,indent=2)+'\n')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
