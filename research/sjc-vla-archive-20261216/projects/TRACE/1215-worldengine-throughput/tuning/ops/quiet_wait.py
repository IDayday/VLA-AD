"""Foreground main-pool wait. No subprocess submission, no writes, no network."""
import sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tuning'))
from priority import P,read,live,ALLOW
job=sys.argv[1]
assert (P/'tasks'/(job+'.json')).is_file()
while True:
    try:
        for stage in ('results','invalid'):
            path=P/stage/(job+'.json')
            if path.is_file():
                d=read(path);print(job,d.get('status'),d.get('node'));sys.exit(0 if d.get('status')=='COMPLETE' else 2)
        start=P/'claims'/job/'STARTED.json'
        if start.is_file() and '--complete' not in sys.argv:
            owner=read(start.parent/'OWNER.json')
            assert owner['instance_id'] in ALLOW
            print('STARTED',job,owner['instance_id'],read(start)['time']);sys.exit(0)
    except OSError:pass
    time.sleep(15)
