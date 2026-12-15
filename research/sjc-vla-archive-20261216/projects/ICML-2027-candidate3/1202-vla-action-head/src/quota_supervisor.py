"""Persist the stock weekly watcher's actual stdout and continue the owner's threshold stages."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from quota_event import ROOT,CUTOFF,write

STOCK=Path('/mnt/workspace/codex-quota-monitor/watch.py')
EVENT_SCRIPT=Path(__file__).with_name('quota_event.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def live(pid,threshold):
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        i=args.index(os.fsencode(STOCK))
        return args[i+1:i+3]==[b'--threshold',str(threshold).encode()]
    except (FileNotFoundError, ValueError, PermissionError):
        return False


def journal(event, **values):
    data={'utc':now(),'supervisor_pid':os.getpid(),'event':event,**values}
    with (ROOT/'watcher-history.jsonl').open('a') as stream:
        stream.write(json.dumps(data,ensure_ascii=False)+'\n')
        stream.flush()


def persist(threshold,pid,log):
    write(ROOT/'state.json',{'state':'watching','threshold':threshold,'watcher_pid':pid,'supervisor_pid':os.getpid(),
        'raw_output':str(log),'verified_utc':now(),'cutoff_beijing':CUTOFF.isoformat()})


def latest(log):
    if not log.exists():return None
    for line in reversed(log.read_text().splitlines()):
        if not line.strip():continue
        try:
            event=json.loads(line)
            if isinstance(event,dict) and 'event' in event:return event
        except json.JSONDecodeError:
            continue
    return None


def run(a):
    statefile=ROOT/'state.json'
    previous=json.loads(statefile.read_text()) if statefile.exists() else {}
    if previous.get('state')=='wind_down':
        print(json.dumps(previous,ensure_ascii=False),flush=True)
        return
    threshold=int(previous.get('next_threshold',previous.get('threshold',15)))
    pid=a.adopt_pid or previous.get('watcher_pid')
    raw=a.adopt_log or (Path(previous['raw_output']) if previous.get('raw_output') else None)
    child=None
    while True:
        if pid is None or raw is None:
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            raw=ROOT/f'stock-{stamp}-{threshold}.jsonl'
            with raw.open('xb',buffering=0) as out,raw.with_suffix('.stderr').open('xb',buffering=0) as err:
                child=subprocess.Popen([sys.executable,'-B',str(STOCK),'--threshold',str(threshold)],stdout=out,stderr=err)
            pid=child.pid
            journal('started',threshold=threshold,pid=pid,raw=str(raw))
        else:
            journal('adopted',threshold=threshold,pid=pid,raw=str(raw))
        persist(threshold,pid,raw)
        while True:
            event=latest(raw)
            if event is not None:break
            if child is not None:child.poll()
            if not live(pid,threshold):
                event=latest(raw)
                if event is None:
                    journal('process_lost_without_event',threshold=threshold,pid=pid)
                break
            time.sleep(5)
        if event is None:
            pid=raw=child=None
            time.sleep(2)
            continue
        result=subprocess.run([sys.executable,'-B',str(EVENT_SCRIPT),'event','--threshold',str(threshold)],
                       input=json.dumps(event),text=True,capture_output=True,check=True)
        state=json.loads(result.stdout)
        journal('recorded',threshold=threshold,reason=event['event'],state=state['state'],raw=str(raw))
        print(result.stdout.strip(),flush=True)
        if state['state']!='restart':return
        threshold=state['next_threshold']
        pid=raw=child=None


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--adopt-pid',type=int);p.add_argument('--adopt-log',type=Path)
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
