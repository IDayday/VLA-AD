"""Test whether tying a full driving decision to a specific visible cause and ongoing ego motion changes execution."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,math,re,time
from pathlib import Path
from state import DATA,WORK3,read,write,submit,exclusive,retry_io
from card_search import lower_initial
from sequence_search import sentences
from screen_search import key,acceptance_state,fixed
from guided_candidates import history_statement

def choices(t,s):
    fact=s.get('fact','').strip().rstrip('.')
    if not fact or not s.get('release') or not s.get('evidence'):return []
    e=fixed(WORK3/'evidence'/t/'ready.json');out={}
    for opt in sentences(s):
        if opt['construction']!='concurrent_controls_then_release':continue
        plan=opt['text'];n=s['now'][opt['action_option']]
        h=history_statement(e,n)
        texts=[('visible_reason_current_action_release',fact+'. '+plan)]
        if h and h.lower() not in fact.lower():
            texts.append(('ego_motion_and_obstacle',h+'. '+fact+'. '+plan))
            if re.match(r'^(?:The|A|An|There|Several|Both|Parked|Oncoming|Traffic)\b',fact) and len(fact.split())<21:
                texts.append(('combined_current_cause',h+' and '+lower_initial(fact)+', so '+lower_initial(plan)))
        for mode,txt in texts:
            if not 6<=len(txt.split())<=75 or txt.count('..') or any(v in txt for v in '<>'):continue
            out[txt]={'key':key(txt),'text':txt,'action_index':opt['action_option'],'construction':mode}
    return list(out.values())
def official(t,source,s,o,parent):
    p=DATA/'grounded-context-proposals'/t/f'{o["key"]}.json'
    write(p,dict(token=t,text=o['text'],method='grounded_context_sequence',strategy='把原图中已核实的风险原因、当下执行约束和可见放行条件放在一份完整决策中，所引用自车运动仅来自输入历史。',
                 evidence=s['evidence'],parent=str(parent),construction=o['construction'],author_source=str(source)))
    try:return submit(t,p)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        return str(e)
def direct(args):
    t,p,source,s,opts=args
    text=next((o for o in opts if o['construction']=='visible_reason_current_action_release'),opts[0])
    res=official(t,source,s,text,source);write(p/'direct.json',{'request':res,'key':text['key']})
def main():
    root=DATA/'screen/grounded-context';root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
            done,L=acceptance_state();done.update(read(DATA/'accepted-pairs.json'));best={}
            for k,v in L['runs'].items():
                t=k.split('/')[0]
                if v['safe'] and t not in done:best[t]=max(v['mean'],best.get(t,0))
            for f in root.glob('*/screen-scores.json'):
                p=f.parent;end=p/'promotion.json'
                if end.exists():continue
                t=p.name;cfg=read(p/'batch.json');s=read(Path(cfg['source']));r=read(f)['results'];res=[]
                if t not in done and cfg['source_hash']==key(json.dumps(s,sort_keys=True,ensure_ascii=False)):
                    for o in [o for o in cfg['options'] if r[o['key']]['accepted']][:3]:res.append(official(t,cfg['source'],s,o,p))
                write(end,{'official_requests':res,'screened':len(r),'hits':sum(v['accepted'] for v in r.values())})
            pending=max(0,145-len(list((DATA/'incoming').glob('*.json'))));q=len(list((DATA/'screen-incoming').glob('context-*.json')));directs=[]
            for t in sorted(best,key=lambda t:(-best[t],t)):
                p=root/t;src=DATA/'sequences'/f'{t}.json'
                if not src.exists() or (p/'skip').exists():continue
                needs_direct=not (p/'direct.json').exists() and pending>len(directs)
                needs_screen=not (p/'batch.json').exists() and q<6
                if not (needs_screen or needs_direct):continue
                s=read(src);opts=choices(t,s)
                if not opts:p.mkdir(exist_ok=True);(p/'skip').touch();continue
                first=next((o for o in opts if o['construction']=='visible_reason_current_action_release'),opts[0])
                if needs_direct:directs.append((t,p,src,s,opts))
                if needs_screen:
                    groups={}
                    for o in opts:
                        if o!=first:groups.setdefault((o['construction'],o['action_index']),[]).append(o)
                    ordered=[]
                    while any(groups.values()) and len(ordered)<9:
                        for a in groups.values():
                            if a:ordered.append(a.pop(0))
                            if len(ordered)>=9:break
                    if ordered:
                        write(p/'batch.json',dict(token=t,source=str(src),source_hash=key(json.dumps(s,sort_keys=True,ensure_ascii=False)),options=ordered))
                        (p/'native-tree').touch();write(DATA/'screen-incoming'/f'context-{time.time_ns()}-{t}.json',str(p));q+=1
                if len(directs)>=min(35,pending) and q>=6:break
            list(pool.map(lambda arg:retry_io(direct,arg),directs))
            time.sleep(14)
if __name__=='__main__':
    with exclusive(DATA/'grounded-context.lock',wait=True):main()
