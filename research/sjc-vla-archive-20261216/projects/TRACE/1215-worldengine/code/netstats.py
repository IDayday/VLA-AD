"""Aligned cumulative and sliding-window time/bytes across all sources."""
import datetime,os,time,json,collections,sys
from pathlib import Path
from catalog import ROOT
def snap():
    total=collections.Counter()
    for d in (ROOT/'tmp/parts').iterdir():
        for p in d.iterdir():
            try:kind='DLC' if ('.probe' in p.name or '.trace-we' in p.name) else ('DSW' if '.writing' in p.name else 'accepted')
            except OSError:continue
            try:total[kind]+=p.stat().st_size
            except OSError:continue
    src=ROOT/'receipts/downloads'
    total['verified']=sum(json.loads(p.read_text())['size'] for p in src.glob('*.json'))
    return {'time':time.time(),**total}
if __name__=='__main__':
    p=ROOT/'logs/net-windows.jsonl'
    for _ in range(int(sys.argv[1]) if len(sys.argv)>1 else 1):
        data=snap();print(data,flush=True)
        with p.open('a') as fp: print(json.dumps(data),file=fp)
        time.sleep(10)
