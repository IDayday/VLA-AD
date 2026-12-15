"""Test native-model rephrasings of visually verified action targets; formally replay plausible hits."""
from pathlib import Path
from collections import defaultdict
import json,time,math,re
from state import DATA,WORK3,read,write,submit,exclusive
from screen_search import key,acceptance_state,submitted,fixed
SPECIAL=(r'\b(accelerat\w*|speed up|build speed|increase speed)\b',r'\b(overtak\w*|pass the stopped|pass the parked)\b',
         r'\b(merg\w*|change lanes?)\b',r'\b(revers\w*|back up)\b',r'\b(red light|red signal)\b',r'\b(green light|green signal)\b',
         r'\b(child|children)\b',r'\b(pedestrian\w*|people|person|walker\w*)\b',r'\b(cyclist\w*|bicycl\w*|bike|rider)\b',
         r'\b(truck|lorry|pickup)\b',r'\b(minivan|van|shuttle)\b',r'\b(emergency|ambulance|police)\b')
def appropriate(text,fact,intent):
    if any(ch in text for ch in ('"',':',';')) or text.startswith(('You should','I would recommend','The revised','Revised')):return False
    for pat in SPECIAL:
        if re.search(pat,text,re.I) and not re.search(pat,fact+' '+intent,re.I):return False
    return set(re.findall(r'\b\d+(?:\.\d+)?\b',text))<=set(re.findall(r'\b\d+(?:\.\d+)?\b',fact+' '+intent))
def promote(folder,done):
    dst=folder/'promotion.json'
    if dst.exists():return
    cfg=read(folder/'author.json');t=cfg['token'];opts=read(folder/'batch.json')['options'];sc=read(folder/'screen-scores.json')['results']
    subject=read(Path(cfg['source']));res=[];allowed=[]
    if t not in done and subject.get('fact')==cfg['fact']:
        old=submitted(t)
        for o in opts:
            goal=cfg['plans'][o['action_option']]
            if not appropriate(o['text'],cfg['fact'],goal) or o['text'] in old:continue
            z=sc[o['key']]
            if z['accepted'] or (z['safe'] and z['above70']>=2 and z['mean']>=.66):allowed.append(o)
        for o in sorted(allowed,key=lambda a:(not sc[a['key']]['accepted'],-sc[a['key']]['mean']))[:3]:
            p=DATA/'author-proposals'/t/f'{o["key"]}.json'
            write(p,{'token':t,'text':o['text'],'strategy':cfg['plans'][o['action_option']],'method':'native_author','parent':str(folder),'evidence':subject['evidence']})
            try:res.append(submit(t,p))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(dst,{'official_requests':res,'eligible_wordings':len(allowed),'screened':len(opts)})
def main():
    root=DATA/'screen/author';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,state=acceptance_state();roster=read(DATA/'roster.json')
        for b in (root,DATA/'screen/author-pilot'):
            for p in b.glob('*/screen-scores.json'):promote(p.parent,done)
        assigned=list(root.glob('*/author.json'))
        waiting=len(list((DATA/'screen-incoming').glob('author-*.json')))
        if waiting<3 and len(assigned)<read(DATA/'author-budget.json')['scenes']:
            completed_by_group=defaultdict(int)
            for f in assigned:completed_by_group[roster[f.parent.name]['group']]+=1
            rank=[]
            for f in (DATA/'cards').glob('*.json'):
                t=f.stem
                if t not in roster or t in done or (root/t/'author.json').exists() or (DATA/'screen/author-pilot'/t).exists():continue
                ref=DATA/'reference-tests'/f'{t}.json'
                if not ref.exists():continue
                gx=fixed(ref).get('closest_tested_passing',{});amp=gx.get('mean_xy_displacement_m',10.)
                rank.append((completed_by_group[roster[t]['group']],amp,-roster[t]['best_safe_mean'],t))
            for _,_,_,t in sorted(rank):
                if waiting>=5:break
                f=DATA/'cards'/f'{t}.json';card=read(f)
                if not isinstance(card.get('actions'),list) or not card.get('actions') or not all(isinstance(v,str) for v in card['actions']):continue
                seq=DATA/'sequences'/f'{t}.json'
                plans=card['actions'][:2]
                if seq.exists():
                    h=read(seq)
                    if h.get('now') and h.get('maintain'):
                        # The generation prompt can state the condition in more detail than the final sentence.
                        plans=plans[:1]+[' '.join([h['now'][0],h['maintain'][0],h.get('release','')]).strip()]
                e=fixed(WORK3/'evidence'/t/'ready.json');p=root/t;orig=e['reasoning']
                write(p/'author.json',dict(token=t,original=orig,words=len(orig.split()),fact=card['fact'],plans=plans,source=str(f)))
                write(p/'batch.json',dict(token=t,options=[]));(p/'native-author').touch()
                write(DATA/'screen-incoming'/f'author-{time.time_ns()}-{t}.json',str(p));waiting+=1
        time.sleep(18)
if __name__=='__main__':
    with exclusive(DATA/'author-search.lock',wait=True):main()
