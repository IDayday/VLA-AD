"""Run the three closed-loop scenes on distinct assigned cards of one worker node."""

import argparse
import json
import os
from pathlib import Path
import subprocess


TASK=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    args=ap.parse_args()
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    scenes=json.loads((TASK/'data/phase2-nurec/scenes.json').read_text())
    if len(devices)<len(scenes) or len(set(devices))!=len(devices):
        raise ValueError('Expected one distinct allocated card per closed-loop scene')
    root=TASK/'work/phase2-nurec'/args.run
    root.mkdir(parents=True)
    jobs={}
    for i,(device,case) in enumerate(zip(devices,scenes)):
        kind=case['category']
        command=['/bin/bash','code/run_phase2.sh','run',case['manifest'],str(root/kind),
                 '--port-base',str(27200+30*i)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,ALPASIM_NATIVE_CACHE_DIR=str(root/'cache'/kind))
        with (root/f'{kind}.log').open('w') as log:
            jobs[kind]=subprocess.Popen(command,cwd=TASK,env=env,stdout=log,stderr=log)
        print(kind,device,jobs[kind].pid,flush=True)
    result={kind:job.wait() for kind,job in jobs.items()}
    (root/'exit-codes.json').write_text(json.dumps(result,indent=2)+'\n')
    return int(any(result.values()))


if __name__=='__main__':
    raise SystemExit(main())
