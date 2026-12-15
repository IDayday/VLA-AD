"""Evaluate all declared trials on an identical TUNE panel using both official protocols."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grid',type=Path,required=True);parser.add_argument('--runs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--panel',type=Path);parser.add_argument('--workers',type=int,default=24);parser.add_argument('--include-midpoint',action='store_true');args=parser.parse_args()
    declarations=[];data=json.loads(args.grid.read_text());args.output.mkdir(parents=True,exist_ok=True)
    for trial in data['trials']:
        name=trial['name'];root=args.runs/name
        if not (root/'complete.json').is_file():raise ValueError('Incomplete training '+name)
        declarations+=['--predictions',f'{name}={root}/TUNE-plans.json']
        if args.include_midpoint:
            for p in sorted(root.glob('TUNE-plans-*.json')):
                declarations+=['--predictions',name+'-step'+p.stem.split('-')[-1]+'='+str(p)]
    extra=[]
    if args.panel is not None:
        values=np.load(args.panel,allow_pickle=False).astype(str).tolist()
        panel=args.output/'panel.json';panel.write_text(json.dumps(values)+'\n');extra=['--panel',str(panel)]
    def score(version):
        folder=args.output/version
        cmd=['bash','src/score_policies.sh','--split','TUNE','--protocol',version,*declarations,*extra,'--output',str(folder),'--workers',str(args.workers)]
        with (args.output/(version+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        result=json.loads((folder/'complete.json').read_text());print(version,result['scenes'],result['elapsed_s'],flush=True)
        return version,result['models']
    with ThreadPoolExecutor(2) as executor:results=dict(executor.map(score,['v1','v2']))
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
