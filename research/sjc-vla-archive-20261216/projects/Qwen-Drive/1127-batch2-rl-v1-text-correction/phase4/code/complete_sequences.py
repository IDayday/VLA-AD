"""Replay remaining distinct primary/holding combinations with their original, verified release condition."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time,json
from pathlib import Path
from state import DATA,WORK3,read,write,submit,exclusive,retry_io
from screen_search import key,acceptance_state
from sequence_search import sentences

def submit_one(args):
    t,o,src,spec,parent,receipt=args
    p=DATA/'complete-sequence-proposals'/t/f'{o["key"]}.json'
    write(p,dict(token=t,text=o['text'],method='verified_sequence_alternative',construction=o['construction'],parent=str(parent),
                 evidence=spec['evidence'],strategy='在同一已核实的放行条件下，比较由审阅者确认可同时实行的另一项当前行动与保持约束。',author_source=str(src)))
    try:job=submit(t,p)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        job=str(e)
    write(receipt,{'job':job})
def main():
    with ThreadPoolExecutor(4) as workers:
        while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
            done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));q=len(list((DATA/'incoming').glob('*.json')))
            if q>=170:time.sleep(12);continue
            best={}
            for k,v in l['runs'].items():
                t=k.split('/')[0]
                if v['safe'] and t not in done:best[t]=max(v['mean'],best.get(t,0))
            offers=[]
            for src in (DATA/'sequences').glob('*.json'):
                t=src.stem
                if t not in best:continue
                spec=read(src);first=DATA/'sequence-direct'/t/f'{key(json.dumps(spec,sort_keys=True,ensure_ascii=False))}.json'
                if not first.exists():continue
                old=read(first)['text']
                for o in sentences(spec):
                    if o['construction']!='concurrent_controls_then_release' or o['text']==old:continue
                    sent=DATA/'complete-sequence-sent'/t/f'{o["key"]}.json'
                    if not sent.exists():offers.append((o['action_option']==0,-best[t],t,(t,o,src,spec,first,sent)))
            # Give each scene one new phase combination before filling additional variants.
            groups={}
            for _,_,t,v in sorted(offers,key=lambda x:x[:3]):groups.setdefault(t,[]).append(v)
            batch=[]
            while len(batch)<min(60,170-q) and any(groups.values()):
                for rows in groups.values():
                    if rows:batch.append(rows.pop(0))
                    if len(batch)>=min(60,170-q):break
            list(workers.map(lambda v:retry_io(submit_one,v),batch));time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'complete-sequences.lock',wait=True):main()
