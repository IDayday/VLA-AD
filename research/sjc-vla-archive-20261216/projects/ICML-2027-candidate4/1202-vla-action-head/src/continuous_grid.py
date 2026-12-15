"""Run each independently seeded direct-policy trial on one allocated device."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grid',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--trainer',default='src/continuous_train.py');parser.add_argument('--devices',type=int,default=16);parser.add_argument('--processes-per-device',type=int,default=1);args=parser.parse_args()
    config=json.loads(args.grid.read_text());trials=config['trials'];devices=os.getenv('CUDA_VISIBLE_DEVICES','').split(',')
    if devices==['']:devices=[str(i) for i in range(args.devices)]
    if len(devices)!=args.devices:raise ValueError('Device allocation differs from declared grid')
    args.out.mkdir(parents=True,exist_ok=True);logs=args.out/'logs';logs.mkdir(exist_ok=True);start=time.monotonic()
    # Each lane owns a specific device for its entire sequence. Independent models do not synchronize gradients.
    slots=devices*args.processes_per_device
    lanes=[trials[i::len(slots)] for i in range(len(slots))]
    def run(job):
        idx,parts=job;gpu=slots[idx];done=[]
        for trial in parts:
            name=trial['name'];out=args.out/name
            if out.exists():raise FileExistsError(out)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            with (logs/(name+'.log')).open('x') as f:
                subprocess.run([sys.executable,'-B','-u',args.trainer,'--recipe',str(args.grid),'--trial',name,'--out',str(out)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            if not (out/'complete.json').is_file():raise ValueError('Missing optimizer receipt '+name)
            done.append(name);print('Completed',name,flush=True)
        return done
    failures=[];completed=[]
    with ThreadPoolExecutor(len(slots)) as ex:
        jobs={ex.submit(run,(i,lane)):i for i,lane in enumerate(lanes) if lane}
        for task in as_completed(jobs):
            try:completed.extend(task.result())
            except Exception as err:failures.append([jobs[task],repr(err)])
    record=dict(completed=completed,failures=failures,seconds=time.monotonic()-start,devices=devices,grid=str(args.grid));(args.out/'receipt.json').write_text(json.dumps(record,indent=2)+'\n')
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
