"""Summarize this task's receipts, retrying transient remote filesystem reads."""
import argparse
import errno
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
POOL = Path('/mnt/workspace/compute-pool/pools/main')
NODE = 'dlcapsaa397jh5ti-master-0'


def read(path):
    for attempt in range(5):
        try:
            return json.loads(Path(path).read_bytes())
        except OSError as error:
            if error.errno not in (errno.ESTALE, errno.EIO, errno.EAGAIN) or attempt==4:
                raise
            time.sleep(.05*2**attempt)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--await-job');p.add_argument('--interval',type=int,default=60)
    a=p.parse_args()
    while True:
        if a.await_job:
            path=POOL/'results'/(a.await_job+'.json')
            if path.exists():
                result=read(path)
                print(json.dumps({k:result[k] for k in ['task','status','time','node','returncode']}),flush=True)
                if result['status']!='COMPLETE' or result['node']!=NODE:raise SystemExit(2)
                return
            time.sleep(a.interval)
            continue
        current=read(POOL/'nodes'/NODE/'LIVE.json')
        names=sorted({f.stem.replace('-submission','') for f in (ROOT/'evidence').glob('c3-*-submission.json')})
        states={}
        for n in names:
            result=POOL/'results'/(n+'.json')
            states[n]=read(result)['status'] if result.exists() else ('RUNNING' if (POOL/'claims'/n/'STARTED.json').exists() else 'WAITING')
        print(json.dumps({'time':current['time'],'live_tasks':[x['id'] for x in current.get('tasks',[])],
                          'states':states},indent=2,ensure_ascii=False));return

if __name__=='__main__':main()
