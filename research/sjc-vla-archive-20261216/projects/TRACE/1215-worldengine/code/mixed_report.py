import datetime,json
from pathlib import Path
from catalog import ROOT,write
recs=sorted([json.loads(x.read_text()) for x in (ROOT/'receipts/mixed').glob('*.json')],key=lambda d:d['started'])
if len(recs)!=3 or not all('finished' in r for r in recs):raise SystemExit('pending')
def compare(rows):
    begin=min(x['started'] for x in rows);end=max(x['finished'] for x in rows)
    b=sum(int(x.split()[4]) for x in (ROOT/'logs/fetch.log').read_text().splitlines() if ' range data/sim_engine/assets/navtrain/assets/part001.' in x and begin<=datetime.datetime.fromisoformat(x.split()[0]).timestamp()<=end)
    h=sum(x['total_bytes'] for x in rows)
    return dict(start=begin,end=end,seconds=end-begin,nodes=sorted({x['node'] for x in rows}),files=[x['part'] for x in rows],HF_received=h,HF_completed=sum(x['complete_bytes'] for x in rows),MS_completed=b,MS_MB_s=b/1e6/(end-begin),HF_received_MB_s=h/1e6/(end-begin))
d={'first_overlap':compare(recs[:2]),'all':compare(recs)}
write(ROOT/'receipts/mixed-window.json',d);print(d)
