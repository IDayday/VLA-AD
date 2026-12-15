from dr_common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--file',action='append',required=True);p.add_argument('--seconds',type=int,default=60);a=p.parse_args();tic=time.monotonic()
while True:
 ignored=read(ROOT/'resources/EXPLAINED_FAILURES.json')['ids'] if (ROOT/'resources/EXPLAINED_FAILURES.json').exists() else [];bad=[str(p) for p in (POOL/'results').glob('dr1_*.json') if p.stem not in ignored and read(p)['status']=='FAILED']
 if bad:print(json.dumps(dict(event='FAILED',files=bad)),flush=True);raise SystemExit(3)
 if all(Path(p).exists() for p in a.file):print(json.dumps(dict(event='READY',files=a.file,seconds=time.monotonic()-tic)),flush=True);break
 time.sleep(a.seconds)
