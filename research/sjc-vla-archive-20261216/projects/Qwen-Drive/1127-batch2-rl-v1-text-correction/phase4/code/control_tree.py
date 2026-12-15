"""Shortlist natural, time-specific corrections with a scene-specific observation using the native-token search."""
import re
import time
from pathlib import Path
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import acceptance_state,key,fixed
from card_search import lower_initial

def render(t,control):
    fact=control.get('fact','').strip().rstrip('.')
    if not fact or not fact.isascii() or len(fact.split())>27:return []
    original=fixed(WORK3/'evidence'/t/'ready.json')['reasoning']
    out={}
    for action in control.get('texts',[]):
        if not isinstance(action,str) or not action.isascii():continue
        action=action.strip().rstrip('.')
        if not action:continue
        choices=[('action_with_visible_reason',action+'. '+fact+'.'),('observation_then_action',fact+'. '+action+'.')]
        if not re.search(r'[.!?;:]|\bbecause\b',fact+' '+action,re.I):
            if not action.startswith(('If ','Once ','As ','After ','Before ','When ')):
                choices.append(('action_because',action+' because '+lower_initial(fact)+'.'))
            choices.append(('observation_so',fact+', so '+lower_initial(action)+'.'))
        for mode,text in choices:
            if text==original or text in out or len(text.split())>max(38,2*len(original.split())):continue
            out[text]={'key':key(text),'text':text,'action':action+'.','construction':mode}
    return sorted(out.values(),key=lambda x:(abs(len(x['text'].split())-len(original.split())),len(x['text'])))

def promote(folder,done):
    finished=folder/'promotion.json'
    if finished.exists():return
    cfg=fixed(folder/'batch.json');t=cfg['token'];spec=read(DATA/'control-language'/f'{t}.json')
    rows=read(folder/'screen-scores.json')['results'];requests=[]
    if t not in done and spec.get('fact')==cfg['fact']:
        eligible=[o for o in cfg['options'] if o['action'].rstrip('.') in {s.rstrip('.') for s in spec['texts']} and rows[o['key']]['accepted']]
        for o in eligible[:3]:
            p=DATA/'control-tree-proposals'/t/f'{o["key"]}.json'
            write(p,dict(token=t,text=o['text'],method='time_control_context',parent=str(folder),strategy=spec.get('relative_change') or '根据已验证控制时机与当前可见原因明确动作。',
                        evidence=spec['evidence'],control_test=str(DATA/'control-tests'/f'{t}.json'),construction=o['construction']))
            try:requests.append(submit(t,p))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(finished,{'formally_requested':requests,'screened':len(rows),'positive':sum(x['accepted'] for x in rows.values())})

def main():
    root=DATA/'screen/control-tree';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,ledger=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));roster=read(DATA/'roster.json')
        for p in root.glob('*/screen-scores.json'):promote(p.parent,done)
        waiting=len(list((DATA/'screen-incoming').glob('controltree-*.json')))
        if waiting<3:
            ranking=[]
            for p in (DATA/'control-language').glob('*.json'):
                t=p.stem
                if t in done or (root/t/'batch.json').exists() or (root/t/'skip').exists():continue
                g=DATA/'control-tests'/p.name
                if not g.exists():continue
                c=fixed(g);test=c.get('repair')
                if not test:continue
                b=fixed(Path(c['parent'])/'decision.json')
                ranking.append((-b['above70'],-b['mean'],test['average_xy_m'],t,p))
            for _,_,_,t,p in sorted(ranking):
                if waiting>=6:break
                z=read(p);dest=root/t;opts=render(t,z)
                if not opts:
                    dest.mkdir(exist_ok=True);(dest/'skip').touch();continue
                write(dest/'batch.json',dict(token=t,source=str(p),options=opts,fact=z['fact']))
                (dest/'native-tree').touch()
                write(DATA/'screen-incoming'/f'controltree-{time.time_ns()}-{t}.json',str(dest))
                waiting+=1
        time.sleep(18)
if __name__=='__main__':
    with exclusive(DATA/'control-tree.lock',wait=True):main()
