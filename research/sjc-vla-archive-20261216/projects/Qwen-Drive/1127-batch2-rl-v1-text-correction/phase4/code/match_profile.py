"""Check measured text length and selected trajectory summaries for each score-near case."""
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from collections import defaultdict
from statistics import median,mean
from state import DATA,WORK3,read,write,case,SEEDS
from summary import allowed_review_option

def simple(t,row,audit):
    folder=DATA/'length-response'/f'{t}.json'
    if folder.exists():return
    review=read(Path(row['prior_review'])); opts=[]
    for stage in [WORK3,DATA]:
        for p in (stage/'jobs'/t).glob('*/decision.json'):
            d=read(p);style=d['style']
            if not d['safe'] or d['accepted']:continue
            if stage==WORK3 and not allowed_review_option({'format':'v3','path':str(p.parent),'style':style},review):continue
            if stage==DATA and audit.get(f'{t}/{p.parent.name}',{}).get('verdict')=='exclude':continue
            opts.append((d['mean'],style['token_delta'],d['above70'],str(p.parent),style['corrected']))
    if len(opts)<4:return
    # Length correlations are descriptive within one scene, with no causal claim.
    best=sorted(opts,reverse=True)[:3]
    shortlisted=[(s,g,h,p,x) for s,g,h,p,x in opts if h>=1 or s>.63]
    if not shortlisted:return
    groups=defaultdict(list)
    for s,g,h,p,x in opts:groups[g].append((s,h))
    bins=[{'delta':g,'n':len(v),'mean':mean(x[0] for x in v),'best':max(x[0] for x in v)} for g,v in sorted(groups.items())]
    write(folder,{'token':t,'versions':len(opts),'highest_safe_mean':best[0][0],
        'top':[{'mean':s,'delta':g,'n_high':h,'path':p,'text':x} for s,g,h,p,x in best], 'by_delta':bins})
def main():
    roster=read(DATA/'roster.json');A=read(DATA/'accepted-pairs.json');L=read(DATA/'ledger-state.json')
    # Only read decisions for cases close to the gate in the current campaign.
    close={k.split('/')[0] for k,v in L['runs'].items() if v['safe'] and v['mean']>=.59}
    with ThreadPoolExecutor(2) as e:list(e.map(lambda t:simple(t,roster[t],L['audit']),sorted(close-set(A))))
if __name__=='__main__':main()
