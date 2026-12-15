from datetime import datetime
import json,glob
from pathlib import Path
from catalog import ROOT,write
from collections import defaultdict
runs=[json.loads(p.read_text()) for p in sorted((ROOT/'receipts/probes').glob('*-window-*.json'))]
trace=[json.loads(i) for i in (ROOT/'logs/net-windows.jsonl').read_text().splitlines()]
sentinel=max(r['finished'] for r in runs)
x=trace[0];y=next(d for d in trace if d['time']>sentinel+4)
delta=y['time']-x['time']
counts=[sum(e['bytes'] for e in r['events'] if x['time']<e['finish']<=y['time']) for r in runs]
def total(d):return sum(d[k] for k in ['verified','accepted','DSW'])
assert x.get('DLC',0)+y.get('DLC',0)==0 or x['time']<min(r['started'] for r in runs)
dsw=0;baseline=0
import time
st=datetime.fromisoformat('2026-12-15T05:24:00+00:00').timestamp()
en=datetime.fromisoformat('2026-12-15T05:57:20+00:00').timestamp()
for line in (ROOT/'logs/fetch.log').read_text().splitlines():
 parts=line.split()
 if len(parts)>=6 and parts[1]=='range':
  stamp=datetime.fromisoformat(parts[0]).timestamp()
  if x['time']<stamp<=y['time']:dsw+=int(parts[4])
  if st<stamp<=en:baseline+=int(parts[4])
out=dict(metric='completed byte ranges / elapsed seconds, decimal MB/s; excludes unfinished ranges',from_utc=datetime.fromtimestamp(x['time']).astimezone().isoformat(),to_utc=datetime.fromtimestamp(y['time']).astimezone().isoformat(),seconds=delta,dsw=dsw/1e6/delta,dlc={r['node']:n/1e6/delta for n,r in zip(counts,runs)},total=(dsw+sum(counts))/delta/1e6,dsw_alone=baseline/(en-st)/1e6,baseline_sec=en-st,dlc_bytes=sum(counts))
print(out);write(ROOT/'receipts/download-window.json',out)
