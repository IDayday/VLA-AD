"""Task-local bounded ESTALE read retries around the unchanged public monitor."""
from pathlib import Path
import argparse,errno,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import watch_public_group_acknowledged_v1 as original

snapshot=original.snapshot

def resilient_snapshot(pool,group):
    for attempt in range(8):
        try:
            result=snapshot(pool,group)
            if attempt:print(json.dumps(dict(event='PUBLIC_SNAPSHOT_READ_RECOVERED',group=group,attempts=attempt+1)),flush=True)
            return result
        except OSError as error:
            if error.errno!=errno.ESTALE or attempt==7:raise
            time.sleep(min(15.,2.**attempt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--audit',required=True);a=p.parse_args()
    original.snapshot=resilient_snapshot
    raise SystemExit(original.main(a.group,a.audit))
