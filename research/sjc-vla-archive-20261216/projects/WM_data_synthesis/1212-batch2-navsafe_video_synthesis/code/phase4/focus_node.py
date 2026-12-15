"""Run the targeted second pass on public pool devices, with all ranks kept resident."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from cohort import WORK, REC, lines, read, save, digest, progress


def main():
    p=argparse.ArgumentParser()
    p.add_argument('selection')
    p.add_argument('output')
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--rank',type=int)
    args=p.parse_args()
    source=WORK/args.selection
    rows=lines(source)
    folder=WORK/args.output
    if args.rank is not None:
        from focus import run
        todo=[r for r in rows[args.rank::16] if not (folder/(r['sample_id']+'.json')).exists()]
        if todo:
            run(todo,folder,args.batch)
        return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==len(set(devices))==16
    assert len({r['sample_id'] for r in rows})==len(rows)>=16
    logdir=WORK/'runs'/args.output
    logdir.mkdir(parents=True,exist_ok=True)
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(input_sha256=digest(source),batch=args.batch,n=len(rows),devices=len(devices),
              scripts={f:digest(Path(__file__).with_name(f)) for f in ('focus.py','judge.py','focus_node.py')})
    if (logdir/'spec.json').exists() and read(logdir/'spec.json')!=spec:
        raise ValueError('Incompatible resume')
    save(logdir/'spec.json',spec)
    start=time.monotonic()
    jobs=[]
    progress(0,len(rows),args.output)
    for index,device in enumerate(devices):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,HF_HUB_DISABLE_PROGRESS_BARS='1')
        with (logdir/f'{index:02}.log').open('a') as log:
            jobs.append(subprocess.Popen([sys.executable,'-u','-B',*sys.argv,'--rank',str(index)],
                                         stdout=log,stderr=subprocess.STDOUT,env=env))
    while any(child.poll() is None for child in jobs):
        time.sleep(5)
        progress(len(list(folder.glob('*.json'))),len(rows),args.output)
    failed=[i for i,job in enumerate(jobs) if job.wait()!=0]
    if failed:
        raise RuntimeError(f'Failed ranks {failed}')
    results=[read(folder/(r['sample_id']+'.json')) for r in rows]
    for row,record in zip(rows,results,strict=True):
        assert row['sample_id']==record['sample_id']
        assert record['board_sha256']==digest(WORK/'pixels'/row['sample_id']/'board.jpg')
    target=WORK/(args.output+'.jsonl')
    save(target,results)
    save(REC/(args.output+'.json'),dict(spec,elapsed=time.monotonic()-start,sha256=digest(target),
         errors=sum(not r['description'] for r in results)))
    progress(len(results),len(rows),args.output)


if __name__=='__main__':
    main()
