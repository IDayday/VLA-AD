"""Replay visually supported approach, holding and release phases tied to the same road constraint."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import time,json
from state import DATA,WORK3,read,write,submit,exclusive,retry_io
from screen_search import key,acceptance_state
from card_search import lower_initial

def generated(row):
    opts=[]
    for o in row.get('options',[]):
        if not all(isinstance(o.get(i),str) and o[i].strip() for i in ('first','hold','release','why')):continue
        a,b,c=[o[k].strip().rstrip('.') for k in ('first','hold','release')]
        if min(len(x.split()) for x in (a,b,c))<2:continue
        if any(any(s in v for s in ('<','>','\n')) for v in (a,b,c)):continue
        for tag,txt in [('action_constraint_release',a+' and '+lower_initial(b)+'. '+c+'.'),
                        ('separate_action_then_constraint',a+'. '+b+'. '+c+'.'),
                        ('constraint_during_action',b+' and '+lower_initial(a)+'. '+c+'.')]:
            opts.append(dict(text=txt,key=key(txt),construction=tag,why=o['why'],core_action=[a,b,c]))
    return list({o['text']:o for o in opts}.values())
def submit_option(t,o,src,spec,method):
    f=DATA/'event-proposals'/t/f'{o["key"]}.json'
    if not f.exists():write(f,dict(token=t,text=o['text'],method=method,strategy=o['why'],parent=str(src),evidence=spec['evidence'],
                                   core_action=o['core_action'],source_paths=spec.get('source_paths',[]),construction=o['construction']))
    try:return submit(t,f)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        return str(e)
def dispatch(arg):
    t,src,spec,opts,folder=arg
    direct=[o for o in opts if o['construction']=='action_constraint_release']
    official=[submit_option(t,o,src,spec,'event_strategy') for o in direct]
    write(folder/'direct.json',{'requests':official})
def main():
    root=DATA/'screen/event';root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as writers:
        while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
            done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
            pending=[]
            for evidence_file in (DATA/'event-strategy').glob('*.json'):
                t=evidence_file.stem
                if t in done:continue
                spec=read(evidence_file);opts=generated(spec)
                if not spec.get('evidence') or not opts:continue
                source_hash=key(json.dumps(spec,ensure_ascii=False,sort_keys=True));folder=root/t/source_hash
                if not (folder/'direct.json').exists():pending.append((t,evidence_file,spec,opts,folder))
            if len(list((DATA/'incoming').glob('*.json')))<170:
                list(writers.map(lambda r:retry_io(dispatch,r),pending[:30]))
            for f in root.glob('*/*/screen-scores.json'):
                p=f.parent;t=p.parent.name
                if (p/'promotion.json').exists():continue
                gu=DATA/'event-strategy'/f'{t}.json';current=read(gu)
                opts=read(p/'batch.json')['options'];rows=read(f)['results'];res=[]
                if t not in done and key(json.dumps(current,ensure_ascii=False,sort_keys=True))==p.name:
                    for o in [o for o in opts if rows[o['key']]['accepted']][:3]:
                        res.append(submit_option(t,o,gu,current,'event_strategy_screen'))
                write(p/'promotion.json',{'official_requests':res,'screen_hits':sum(z['accepted'] for z in rows.values())})
            waiting=len(list((DATA/'screen-incoming').glob('event-*.json')))
            if waiting<5:
                for f in root.glob('*/*/direct.json'):
                    p=f.parent;t=p.parent.name
                    if t in done or (p/'batch.json').exists():continue
                    gu=DATA/'event-strategy'/f'{t}.json';spec=read(gu)
                    if key(json.dumps(spec,ensure_ascii=False,sort_keys=True))!=p.name:continue
                    opts=[o for o in generated(spec) if o['construction']!='action_constraint_release']
                    if not opts:continue
                    write(p/'batch.json',{'token':t,'options':opts})
                    (p/'native-tree').touch();write(DATA/'screen-incoming'/f'event-{time.time_ns()}-{t}.json',str(p))
                    waiting+=1
                    if waiting>=7:break
            time.sleep(10)
if __name__=='__main__':
    with exclusive(DATA/'event-search.lock',wait=True):main()
