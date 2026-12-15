"""Rank eligible training windows for the eight additional event classes."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv,json
from hashlib import sha256
from pathlib import Path

from deficit_windows import describe,nearest
from geometry import save_json
from prepare_inputs import TASK

BASE=TASK/'work/adaptive/qualified-6000/preflight/combined'
ROOT=TASK/'work/extension'
CODES=('V-7','C-3','V-6','V-9','I-1','C-1','V-5','V-3')


def write_ranking():
    ranking=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())
    if tuple(r['category'] for r in ranking['ranking'][20:])!=CODES:
        raise ValueError('Check the frozen nCoC ranking')
    for r in ranking['ranking'][20:]:r['planned_samples']=125
    save_json(TASK/'inputs/navsafe-ranking-7000.json',ranking)
    with (TASK/'inputs/navsafe-ranking-7000.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=('rank','category','label','scenes','mean_ds','planned_samples'),
                              extrasaction='ignore')
        writer.writeheader()
        writer.writerows(ranking['ranking'])


def rank(job):
    log,rows=job
    result=[]
    for row,turn,route,lead,tail,red in describe(job):
        v=row['speed']
        tags=' '.join(row['tags'])
        junction='intersection' in tags or 'crossed_by' in tags or 'turn' in tags
        pressure=1.7*lead+1.1*tail+1.2*(not route)+.078*min(25,row['nearby'].get('vehicle',0))
        costs={}
        for code in CODES:
            lateral=code in ('V-7','C-3','V-3')
            if lateral and turn>.85:continue
            if code in ('V-9','V-5'):
                if not (junction or row['signal_states'] or row['progress_m']>16):continue
                cost=pressure-.95*junction-.5*(row['signal_states']>0)+.10*abs(v-5.1)
            elif lateral:
                cost=pressure+.7*junction+1.9*turn+.11*abs(v-6.2)-1.1*row['_adj']
            else:
                cost=pressure+.3*junction+.8*turn+.12*abs(v-(6.5 if code=='V-6' else 4.8))
            noise=int(sha256((row['token']+code).encode()).hexdigest()[:6],16)/16777216.
            costs[code]=cost+noise*1.9+1.2*(row['_gap']<4000000)
        result.append((row,costs))
    return result


def main():
    out=ROOT/'windows'
    out.mkdir(parents=True,exist_ok=True)
    write_ranking()
    reserved=defaultdict(list)
    for row in json.loads((BASE/'scenes-for-training.json').read_text()):
        reserved[row['session']].append(row['t0_us'])
    for times in reserved.values():times.sort()
    seen=set((TASK/'records/rejected-source-tokens.txt').read_text().split())
    adj={json.loads(line)['token'] for line in (TASK/'inputs/adjacent-lane-source-windows.jsonl').open()}
    by_log=defaultdict(list)
    for file in sorted((TASK/'inputs').glob('source-windows*.jsonl')):
        for line in file.open():
            r=json.loads(line)
            if r['token'] in seen or not (1.2<r['speed']<12.5 and r['progress_m']>=13.):continue
            seen.add(r['token'])
            gap=nearest(reserved[r['session']],r['t0_us'])
            if gap>=2000000:by_log[r['log']].append(dict(r,_gap=gap,_adj=r['token'] in adj))
    print('ELIGIBLE',sum(map(len,by_log.values())),len(by_log),flush=True)
    groups={code:defaultdict(list) for code in CODES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n,batch in enumerate(pool.map(rank,sorted(by_log.items()),chunksize=4),1):
            for row,costs in batch:
                for code,cost in costs.items():groups[code][row['map']].append((cost,row))
            if n%150==0:print('RANKED',n,flush=True)
    summary={}
    for code,cities in groups.items():
        ranked=[]
        for group in cities.values():
            group.sort(key=lambda pair:(pair[0],pair[1]['token']))
            for i,(cost,r) in enumerate(group):ranked.append((cost+i/4500,r))
        ranked.sort(key=lambda pair:(pair[0],pair[1]['token']))
        # Within each band, avoid spending the first probes on nearly identical seconds.
        ordered=[];deferred=[];t=defaultdict(list)
        from bisect import insort
        for cost,r in ranked:
            series=t[r['session']]
            if nearest(series,r['t0_us'])>=7000000:
                insort(series,r['t0_us']);ordered.append(r)
            else:deferred.append(r)
        with (out/(code+'.jsonl')).open('w') as fp:
            for r in ordered+deferred:fp.write(json.dumps({k:v for k,v in r.items() if not k.startswith('_')},separators=(',',':'))+'\n')
        summary[code]=dict(windows=len(ranked),missing=125,spaced=len(ordered),strict=sum(r['_gap']>=4000000 for r in ordered),cities=Counter(r['map'] for r in ordered))
    save_json(out/'summary.json',summary)
    print('READY',summary,flush=True)


if __name__=='__main__':main()
