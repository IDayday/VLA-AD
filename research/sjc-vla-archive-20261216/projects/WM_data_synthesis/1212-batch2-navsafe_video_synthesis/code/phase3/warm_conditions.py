"""Materialize input geometry for eligible new, non-frozen edits; no generation."""
from common import *
from select3 import quality
import subprocess,argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    rows=[r for r in lines(ROOT/'experts/accepted.jsonl') if r['stage3_source']=='new_edit' and not quality(r)]
    dest=ROOT/'provisional'
    dest.mkdir(exist_ok=True)
    out=[]
    for start in range(0,len(rows),150):
        path=dest/f'proposals-{start:04d}.json'
        receipt=dest/f'cameras-{start:04d}.jsonl'
        summary=receipt.with_suffix('.summary.json')
        if not summary.exists():
            save_json(path,rows[start:start+150])
            subprocess.run(['bash','code/run.sh','prepare_inputs',str(path),str(receipt),'--workers',str(a.workers),'--direct-frames'],cwd=TASK,check=True)
        out.extend(s['sample_id'] for s in read(summary)['rejected'])
    save_json(dest/'exclude.json',out)
    print('READY_FOR_ALLOCATION',len(rows),len(out),flush=True)
if __name__=='__main__':main()
