"""Test the same grounded contingent phases with the currently required maneuver stated last."""
import json,re,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from state import DATA,read,write,submit,exclusive,retry_io
from screen_search import acceptance_state,key
from card_search import lower_initial

def plans(src):
    e=read(src)
    if 'options' in e:
        p=[(x.get('first'),x.get('hold'),x.get('release'),x.get('why')) for x in e['options']]
    else:
        now=e.get('now',[]);hold=e.get('maintain',[])
        p=[(a,b,e.get('release'),'实测当前行动仍有风险，检验优先表达同一受约束的即时动作。') for a,b in zip(now,hold)]
    return e,p
def dispatch(item):
    t,src,cs,source_order,proof=item
    e,rows=plans(src);out=[]
    for i,(a,b,c,why) in enumerate(rows[:2]):
        if not all(isinstance(x,str) and x.strip() for x in (a,b,c)):continue
        a,b,c=[x.strip().rstrip('.') for x in (a,b,c)]
        if not re.search(r'\b(once|until|only when|only after|after|when|if|unless|as soon as)\b',c,re.I):continue
        if 'for now' in (a+' '+b+' '+c).lower():continue
        # Both pieces of advice were approved together for the same obstacle. Separate future release from current action.
        form=(c+'. For now, '+lower_initial(a)+' and '+lower_initial(b)+'.') if i==0 else (c+'. '+b+'. For now, '+lower_initial(a)+'.')
        if len(form.split())>66 or any(s in form for s in ['<','>','\n']):continue
        f=DATA/'current-last-proposals'/t/f'{key(form)}.json'
        write(f,dict(token=t,text=form,evidence=e['evidence'],method='current_action_last',parent=str(proof),construction='conditional_release_then_current_action',
                     author_source=str(src),strategy=why+' 已实测先当前行动、后恢复条件的完整版本。此稿保持两阶段驾驶语义，把此刻必须实施的行动放在末句。'))
        try:out.append(submit(t,f))
        except ValueError as er:
            if 'duplicate' not in str(er) and 'target reached' not in str(er):raise
    write(cs,{'official_requests':out,'author_source':str(src),'matched_parent_scene':t,'order':source_order})

def main():
    with ThreadPoolExecutor(3) as pool:
        while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
            done,L=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
            remaining=max(0,140-len(list((DATA/'incoming').glob('*.json'))))
            if not remaining:time.sleep(12);continue
            last={};best={}
            for k,v in L['runs'].items():
                t,n=k.split('/')
                if t in done:continue
                if t not in best or best[t]<v['mean']:best[t]=v['mean']
                if v['safe'] and not v['accepted']:last[t]=DATA/'jobs'/t/n
            tasks=[]
            for t in sorted(last,key=lambda x:-best[x]):
                for source_order,folder in enumerate(['event-strategy','sequences']):
                    src=DATA/folder/f'{t}.json'
                    if not src.exists():continue
                    # Require a completed trial of this specific action family, not only another text in the scene.
                    official=DATA/('screen/event' if source_order==0 else 'sequence-direct')/t
                    possible=[]
                    if source_order==0:
                        for p in official.glob('*/direct.json'):
                            possible.extend(Path(x) for x in read(p).get('requests',[]) if x.startswith('/'))
                    else:
                        possible=[DATA/'jobs'/t/n for n in [last[t].name]]
                    proof=next((p for p in possible if (p/'decision.json').exists()),None)
                    if proof is None:continue
                    if source_order==1:
                        if not any(official.glob('*.json')):continue
                        # Locate the exact prior direct wording in the accepted task queue.
                        refs={read(q)['text'] for q in official.glob('*.json')}
                        requests=sorted((DATA/'jobs'/t).glob('*/request.json'))
                        proof=next((p.parent for p in requests if (p.parent/'decision.json').exists() and read(p)['proposal']['text'] in refs),None)
                        if proof is None:continue
                    signature=key(json.dumps(read(src),sort_keys=True,ensure_ascii=False));dest=DATA/'current-last-sent'/t/f'{signature}.json'
                    if dest.exists():continue
                    tasks.append((t,src,dest,folder,proof))
                    break
                if len(tasks)>=min(30,remaining):break
            list(pool.map(lambda a:retry_io(dispatch,a),tasks))
            time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'current-last.lock',wait=True):main()
