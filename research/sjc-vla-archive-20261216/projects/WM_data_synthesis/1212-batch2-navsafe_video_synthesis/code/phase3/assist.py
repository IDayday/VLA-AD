"""Pick up late shards of the same finite CPU job when the first batch frees CPUs."""
import argparse,time
from concurrent.futures import ProcessPoolExecutor
from solve import run
from common import *

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('inputs',type=Path);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    root=ROOT/args.name
    config=read(root/'config.json')
    assert digest(args.inputs)==config['inputs']
    for name,sig in config['script'].items():
        if digest(Path(__file__).parent/name)!=sig:raise ValueError('Solver changed')
    chunk=config['chunk']
    rows=sorted(lines(args.inputs),key=lambda r:(r['map'],r['log'],r['index']))
    assert len(rows)==config['n']
    jobs=[(root,k//chunk,rows[k:k+chunk],json.dumps(config['script'],sort_keys=True)) for k in range(0,len(rows),chunk)]
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            pending=[job for job in jobs if not (root/'shards'/f'{job[1]:05d}.json').exists()]
            if len(pending)<args.workers+15:break
            # The main job works from the front. Leave a buffer of pending shards
            # so it will only read completed, signature-checked files from this end.
            block=pending[-args.workers:]
            totals=list(pool.map(run,block))
            print('SHARDS_PENDING',len(pending)-len(block),'CHECKED',sum(r[0] for r in totals),flush=True)
if __name__=='__main__':main()
