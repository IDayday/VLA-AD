"""Mine ordered, separated real interactions for both raw and revised labels."""
from common import *
from inventory import contexts
from collections import defaultdict,deque
from bisect import insort
from deficit_windows import nearest
import numpy as np
from itertools import islice

def diverse(rows,code):
    cities=defaultdict(list)
    for r in rows:
        v=(r['progress_m']>15)+.7*(r['origin']=='nuplan_train_raw')+.6*(r['final_speed']>.7)
        if code in ('C-9','V-4','C-2','C-5','V-2'):v+=min(1.5,abs(r['turn_deg'])/50.)
        if code in ('C-10','V-11'):v+=min(1.,r['oncoming']/3)
        if code=='V-6':v+=min(1.,r['drop_mps']/2.)
        if code=='C-8':v+=float('on_carpark' in r['tags'])
        rand=int(hashlib.sha256((r['token']+code).encode()).hexdigest()[:6],16)/16777216.
        cities[r['map']].append((v+rand*2.,r))
    queues=[deque(r for v,r in sorted(city,key=lambda item:-item[0])) for city in cities.values()]
    while any(queues):
        for q in queues:
            if q:yield q.popleft()

def real_case(r,c):
    return dict(r,sample_id=f"{c}-{r['token']}real",actors=[],stage3_source='real',
                event=dict(kind=c,road_feature='mined_ego_task',choice='observed',
                distance=float(r['progress_m']),clear_after_s=6.4,speed_limit=r['signed_mps'] or 13.4))

def main():
    roles=defaultdict(list)
    for r in contexts():
        if abs(r['turn_deg'])>35 and r['command']!=(0 if r['turn_deg']>0 else 2):continue
        if r['peak_acc']>4.3 or r['peak_lat_acc']>4.:continue
        for code in r['roles']:roles[code].append(r)
    counts={}
    for code in sorted(roles):
        kept=[];times=defaultdict(list)
        for r in diverse(roles[code],code):
            t=times[r['session']]
            if nearest(t,r['t0_us'])<7000000:continue
            insort(t,r['t0_us'])
            kept.append(real_case(r,code))
            if len(kept)>=2300:break
        emit(ROOT/'real'/f'{code}.jsonl',kept)
        counts[code]=len(kept)
        print('REAL',code,len(kept),flush=True)
    save_json(REC/'real-capacity.json',counts)

if __name__=='__main__':main()
