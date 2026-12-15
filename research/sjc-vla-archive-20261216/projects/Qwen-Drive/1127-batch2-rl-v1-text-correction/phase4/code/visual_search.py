"""Propose target-frame camera-conditioned text continuations, then formally replay shortlisted hits."""
import json,re,time
from pathlib import Path
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import acceptance_state,key

def branch(action):
    action=action.strip().strip('.')
    if not action or not action.isascii():return None
    first=re.split(r'[,.;]|\s+(?:and then|because|while|once|until|so that)\s+',action,maxsplit=1,flags=re.I)[0].strip()
    w=first.split()
    if len(w)<3:return None
    count=min(len(w),14)
    if count<len(w) and w[count-1].lower() in ('a','the','on','within','at','and','an','to'):count+=1
    return dict(action=action+'.',fragment=' '.join(w[:count]))
def build(t):
    c=DATA/'control-language'/f'{t}.json';card=DATA/'cards'/f'{t}.json';seq=DATA/'sequences'/f'{t}.json';event=DATA/'event-strategy'/f'{t}.json'
    options=[];evidences=[];facts=[]
    for src,field in [(event,'events'),(c,'texts'),(card,'actions'),(seq,'now')]:
        if not src.exists():continue
        data=read(src);arr=[o['first'] for o in data.get('options',[]) if 'first' in o] if field=='events' else data.get(field,[])
        if not isinstance(arr,list) or not data.get('evidence'):continue
        if data.get('fact') and isinstance(data['fact'],str) and data['fact'].isascii():facts.append(data['fact'])
        evidences.append(data['evidence'])
        for txt in arr[:2]:
            if not isinstance(txt,str):continue
            x=branch(txt)
            if x and all(o['fragment']!=x['fragment'] for o in options):
                options.append({**x,'source':str(src),'source_evidence':data['evidence']});break
    if not options or not facts:return None
    return dict(token=t,fact=' '.join(facts),branches=options[:3],source_evidence=evidences)
def promote(p,done):
    dest=p/'promotion.json'
    if dest.exists():return
    cfg=read(p/'writer.json');t=cfg['token'];opt=read(p/'batch.json')['options'];scores=read(p/'screen-scores.json')['results'];req=[]
    if t not in done:
        for o in [o for o in opt if scores[o['key']]['accepted']][:3]:
            branch=cfg['branches'][o['branch']]
            f=DATA/'visual-writer-proposals'/t/f'{o["key"]}.json'
            write(f,{'token':t,'text':o['text'],'parent':str(p),'method':'camera_conditioned_text','strategy':branch['action'],
                     'evidence':branch['source_evidence'],'proposal_only_forced_fragment':branch['fragment']})
            try:req.append(submit(t,f))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(dest,{'requests':req,'num_texts':len(opt),'hits':sum(v['accepted'] for v in scores.values())})
def main():
    root=DATA/'screen/visual-writer';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for f in root.glob('*/screen-scores.json'):promote(f.parent,done)
        budget=read(DATA/'visual-budget.json')['scenes']
        pending=len(list((DATA/'screen-incoming').glob('visual-*.json')))
        num=len(list(root.glob('*/writer.json')))
        if num<budget and pending<4:
            best={}
            for k,v in l['runs'].items():
                t=k.split('/')[0]
                if v['safe'] and t not in done and not (root/t/'writer.json').exists() and not (root/t/'skip').exists():best[t]=max(best.get(t,0.),v['mean'])
            roster=read(DATA/'roster.json')
            from collections import Counter
            allocated=Counter(roster[p.parent.name]['group'] for p in root.glob('*/writer.json'))
            for t in sorted(best,key=lambda t:(allocated[roster[t]['group']],-best[t],t)):
                if num>=budget or pending>=5:break
                p=root/t;spec=build(t)
                if not spec:p.mkdir(exist_ok=True);(p/'skip').touch();continue
                write(p/'writer.json',spec);write(p/'batch.json',dict(token=t,options=[]));(p/'visual-writer').touch()
                write(DATA/'screen-incoming'/f'visual-{time.time_ns()}-{t}.json',str(p));num+=1;pending+=1
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'visual-search.lock',wait=True):main()
