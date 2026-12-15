"""One persistent process per assigned device. The public worker owns the process group."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from cohort import WORK, REC, read, lines, save, digest, progress


def main():
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=['judge','vision'])
    p.add_argument('selection')
    p.add_argument('output')
    p.add_argument('--batch',type=int,required=True)
    p.add_argument('--rank',type=int)
    p.add_argument('--devices',type=int,default=16)
    args=p.parse_args()
    rows=lines(WORK/args.selection)
    folder=WORK/args.output
    if args.rank is not None:
        if args.engine=='vision':
            from vision import run
        else:
            from judge import run
        subset=rows[args.rank::args.devices]
        run([r for r in subset if not (folder/(r['sample_id']+'.json')).exists()],folder,args.batch)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=args.devices or len(set(devices))!=len(devices):
        raise ValueError(devices)
    if len(rows)<args.devices:
        raise ValueError('Too few samples for this job')
    run=WORK/'runs'/args.output
    run.mkdir(exist_ok=True,parents=True)
    folder.mkdir(exist_ok=True,parents=True)
    ids={r['sample_id'] for r in rows}
    assert len(ids)==len(rows)
    spec=dict(engine=args.engine,batch=args.batch,n=len(rows),devices=args.devices,
              selection=digest(WORK/args.selection),version=digest(Path(__file__).with_name(args.engine+'.py')))
    if (run/'spec.json').exists() and read(run/'spec.json')!=spec:
        raise ValueError('Incompatible resume')
    save(run/'spec.json',spec)
    start=time.monotonic()
    progress(0,len(rows),args.output)
    processes=[]
    for rank,device in enumerate(devices):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,HF_HUB_DISABLE_PROGRESS_BARS='1')
        with (run/f'{rank:02}.log').open('a') as out:
            processes.append(subprocess.Popen([sys.executable,'-u','-B',*sys.argv,'--rank',str(rank)],
                             stdout=out,stderr=subprocess.STDOUT,env=env))
    while any(job.poll() is None for job in processes):
        time.sleep(5)
        completed=len(list(folder.glob('*.json')))
        progress(completed,len(rows),args.output)
    failed=[i for i,j in enumerate(processes) if j.wait()!=0]
    if failed:
        raise RuntimeError(f'Failed devices {failed}')
    records=[read(folder/(r['sample_id']+'.json')) for r in rows]
    assert [r['sample_id'] for r in records]==[r['sample_id'] for r in rows]
    save(WORK/(args.output+'.jsonl'),records)
    save(REC/(args.output+'.json'),dict(spec,elapsed=time.monotonic()-start,sha256=digest(WORK/(args.output+'.jsonl')),
        model_errors=sum(r.get('description') is None for r in records) if args.engine=='judge' else 0))
    progress(len(rows),len(rows),args.output)


if __name__=='__main__':
    main()
