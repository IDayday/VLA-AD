"""Run a complete paired native evaluation within one pool CPU allocation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--panel',type=Path)
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--versions',nargs='+',default=['v1.1','v2.2']);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--workers',type=int,default=28);p.add_argument('--block',type=int,default=8)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();scores={}
    for v in a.versions:
        d=a.out/v;d.mkdir(exist_ok=True)
        base=['--split',a.split,'--version',v,'--predictions',str(a.predictions.resolve()),'--output',str(d),
              '--shards',str(a.shards),'--workers',str(a.workers),'--block',str(a.block)]
        if a.panel:base+=['--panel',str(a.panel.resolve())]
        script=[sys.executable,'-B','-u',str(ROOT/'src/native/score_many.py')]
        subprocess.run([*script,'seal',*base],check=True)
        launched=[]
        for i in range(a.shards):
            log=(d/f'worker-{i}.log').open('a');proc=subprocess.Popen([*script,'score',*base,'--shard',str(i)],stdout=log,stderr=subprocess.STDOUT)
            launched.append((proc,log))
        status=[]
        for proc,log in launched:status.append(proc.wait());log.close()
        if any(status):raise RuntimeError(f'Failed {v} workers: {status}')
        subprocess.run([*script,'merge',*base],check=True)
        j=json.loads((d/'summary.json').read_text());scores[v]={'tokens':j['tokens'],'policies':len(j['policies'])}
        print(json.dumps({'version':v,'completed':scores[v],'elapsed_s':time.monotonic()-start}),flush=True)
    atomic_json(a.out/'PASS.json',{'status':'PASS','versions':scores,'seconds':time.monotonic()-start})

if __name__=='__main__': main()
