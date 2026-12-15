"""Complete residual geometry for newly evaluated case-specific corner edits using the frozen scorer runtime."""
from collections import defaultdict
from pathlib import Path
from state import DATA,WORK3,SEEDS,read,write
from exact_boundaries import spatial
from boundary_search import engine,geometry
def main():
    engine();methods=read(DATA/'method-index.json');groups=defaultdict(list)
    for t in {v[1] for f in (DATA/'near-corners').glob('*.json') for v in read(f)}:
        for q in (DATA/'jobs'/t).glob('*/request.json'):
            k=t+'/'+q.parent.name
            method=methods.get(k)
            if method is None:method=read(q)['proposal'].get('method')
            if method!='corner_clearance' or not (q.parent/'decision.json').exists():continue
            groups[t].append(q.parent)
    for t,paths in groups.items():
        cache,area,_=geometry(t)
        for p in paths:
            dest=DATA/'corner-replay'/t/f'{p.name}.json'
            if dest.exists():continue
            score=read(p/'scoring.json');z={}
            for k,v in score.items():z[k]=spatial(v,cache,area)
            write(dest,{'path':str(p),'token':t,'by_seed':z,'worst_depth_m':max(x['depth_m'] for x in z.values())})
    print(len(groups),sum(map(len,groups.values())),flush=True)
if __name__=='__main__':main()
