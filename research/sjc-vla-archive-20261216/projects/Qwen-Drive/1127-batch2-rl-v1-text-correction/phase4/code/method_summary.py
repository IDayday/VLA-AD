"""Attribute first validated discovery once per scene, and separate style replacements from discovery."""
import csv,time
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from state import DATA,read,write,atomic,exclusive

def repeat():
    ledger=read(DATA/'ledger-state.json');A=read(DATA/'accepted-pairs.json')
    path=DATA/'method-index.json';idx=read(path) if path.exists() else {}
    missing=[k for k in ledger['runs'] if k not in idx]
    def method(k):
        z=read(DATA/'jobs'/k/'request.json')['proposal'];return k,z.get('method') or 'manual'
    with ThreadPoolExecutor(3) as io:
        for k,m in io.map(method,missing):idx[k]=m
    write(path,idx)
    metrics=defaultdict(Counter);scenes=defaultdict(set);passed=defaultdict(set);valid=defaultdict(set);per_scene=defaultdict(list)
    for k,d in ledger['runs'].items():
        t,n=k.split('/');m=idx[k];rec=metrics[m];rec['official_texts']+=1;scenes[m].add(t)
        if not d['accepted']:continue
        rec['numeric_passing_versions']+=1;passed[m].add(t)
        qa=ledger['audit'].get(k)
        if not qa:rec['pending_audit']+=1;continue
        if qa['verdict']=='supported' and qa['execution_alignment'] in ('aligned','partial_aligned'):
            rec['supported_versions']+=1;valid[m].add(t);per_scene[t].append((int(n),m))
        else:rec['withheld_versions']+=1
    for t,p in A.items():
        if p['chosen']['format']!='v4':continue
        if t in per_scene:metrics[min(per_scene[t])[1]]['distinct_discoveries']+=1
        key=t+'/'+p['chosen']['path'].split('/')[-1]
        if key in idx:metrics[idx[key]]['selected_texts']+=1
    fields=['method','official_texts','action_samples','tested_scenes','numeric_passing_versions','numeric_passing_scenes','supported_versions',
            'supported_scenes','distinct_discoveries','selected_texts','withheld_versions','pending_audit']
    rows=[]
    for m,v in metrics.items():
        v.update(action_samples=3*v['official_texts'],tested_scenes=len(scenes[m]),numeric_passing_scenes=len(passed[m]),supported_scenes=len(valid[m]))
        rows.append({k:m if k=='method' else v[k] for k in fields})
    rows.sort(key=lambda r:(-r['distinct_discoveries'],-r['official_texts']))
    with atomic(DATA/'methods.tsv') as tmp:
        with tmp.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fields,delimiter='\t');w.writeheader();w.writerows(rows)
    write(DATA/'method-summary.json',{'completed_official_texts':len(ledger['runs']),'eligible_scene_snapshot':len(A),'rows':rows})
    print(len(idx),len(A),flush=True)
if __name__=='__main__':
    import sys
    with exclusive(DATA/'method-summary.lock',wait=True):
        while True:
            repeat()
            if '--watch' not in sys.argv or (DATA/'end-method-summary').exists():break
            time.sleep(120)
