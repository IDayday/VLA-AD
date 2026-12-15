"""Iterate grounded language around a driver's boundary constraint using worst-corner depth as search feedback."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import math,time,json
import numpy as np
from state import DATA,WORK3,read,write,submit,exclusive,immutable_request,current_requests
from screen_search import key,acceptance_state,fixed
from style_screen import variants
from sequence_search import sentences
from card_search import lower_initial
from conflict_rank import features
from boundary_search import engine

def bank(t):
    result={};cardfile=DATA/'cards'/f'{t}.json'
    card=read(cardfile) if cardfile.exists() else {}
    fact=card.get('fact','').strip().rstrip('.') if isinstance(card.get('fact'),str) else ''
    def add(txt,source,reason,weight):
        if not isinstance(txt,str) or not reason:return
        txt=txt.strip()
        if len(txt.split()) not in range(4,60) or not txt.endswith(('.','!')) or any(c in txt for c in ('<','>','\n')):return
        result.setdefault(txt,{'text':txt,'key':key(txt),'source':str(source),'evidence':reason,'family_weight':weight})
    for req in current_requests(t):
        p=immutable_request(req)['proposal'];m=p.get('method')
        if m not in ('corner_clearance','robust_driving_strategy','event_strategy','grounded_action_veto'):continue
        if (DATA/'audit'/t/f'{req.parent.name}.json').exists() and read(DATA/'audit'/t/f'{req.parent.name}.json')['verdict']=='exclude':continue
        add(p['text'],req,p['evidence'],0 if m=='corner_clearance' else 1)
    for s in card.get('actions',[]):add(s,cardfile,card.get('evidence'),3)
    seqfile=DATA/'sequences'/f'{t}.json'
    if seqfile.exists():
        seq=read(seqfile)
        for o in sentences(seq):
            if o['construction'] in ('paired_controls','concurrent_controls','concurrent_controls_then_release','primary_with_continuous_constraint','first_action_then_release'):
                add(o['text'],seqfile,seq.get('evidence'),3)
    for x in list(result.values()):
        txt=x['text'];source=x['source'];evidence=x['evidence'];w=x['family_weight']
        for var in variants(txt):add(var,source,evidence,w+.5)
        if fact and len(txt.split())<=33:
            add(fact+'. '+txt,source,evidence,w+1)
            if txt.count('.')==1 and txt.endswith('.') and not txt.startswith(('Once ','If ','After ','Before ','When ')) and not any(v in (txt+' '+fact).lower() for v in ('because',' so ')):
                add(txt[:-1]+' because '+lower_initial(fact)+'.',source,evidence,w+1)
    return result

def assess(p,t):
    receipt=p/'geometry.json'
    if receipt.exists():return read(receipt)
    scores=fixed(p/'screen-scores.json')['results'];trajectory=fixed(p/'screen-actions.json')['runs'];metric={}
    for k,m in scores.items():
        if m['accepted']:metric[k]=[0.,0,1];continue
        if not m['safe']:metric[k]=[5.,300,0];continue
        depths=[];counts=0
        for s,comp in m['scores'].items():
            if comp['drivable_area_compliance']>=1:continue
            item,n=features(t,s,trajectory[k][s],comp)
            depths.append(item.get('offroad_m',0));counts+=n
        metric[k]=[max(depths,default=0.),counts,m['above70']]
    write(receipt,metric);return metric

def promote(folder,t,done):
    final=folder/'promotion.json'
    if final.exists():return
    config=fixed(folder/'batch.json');m=fixed(folder/'screen-scores.json')['results'];q=assess(folder,t);sent=[]
    if t not in done:
        for o in [o for o in config['options'] if m[o['key']]['accepted']][:3]:
            p=DATA/'corner-search-proposals'/t/f'{o["key"]}.json'
            write(p,{'token':t,'text':o['text'],'method':'measured_corner_search','parent':str(folder),'evidence':o['evidence'],
                     'strategy':'按同景已确认动作和全时域最差车角的连续边界距离做自然文本搜索，逐噪声正式验收。','author_source':o['source']})
            try:sent.append(submit(t,p))
            except ValueError as e:
                if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
    write(final,{'official_requests':sent,'min_worst_depth_m':min((v[0] for v in q.values()),default=None),'hits':sum(v['accepted'] for v in m.values())})
def build(root,t,guide):
    have=sorted((root/t).glob('*/batch.json'))
    if any(not f.with_name('promotion.json').exists() for f in have):return False
    history=[];seen=set()
    for f in have:
        batch=fixed(f);g=fixed(f.with_name('geometry.json'))
        for x in batch['options']:
            seen.add(x['text']);history.append((g[x['key']][0],g[x['key']][1],x))
    first=guide['closest'][0];old=first['max_depth_m']
    if len(have)>=3:return False
    if len(have)>=2 and min([q[0] for q in history],default=2.)>=old:return False
    full=bank(t)
    if not full:return False
    original=fixed(WORK3/'evidence'/t/'ready.json')['reasoning']
    tested={immutable_request(f)['proposal']['text'] for f in current_requests(t)}
    for source in (WORK3/'jobs'/t).glob('*/request.json'):tested.add(fixed(source)['proposal']['text'])
    for d in ('search','sequence','refine'):
        for f in (DATA/'screen'/d/t).glob('*/batch.json'):seen.update(x['text'] for x in fixed(f)['options'])
    best=[h[2] for h in sorted(history,key=lambda q:q[:2])[:2]]
    for item in best:
        for v in variants(item['text']):
            if len(v.split())<=58:full.setdefault(v,{**item,'text':v,'key':key(v),'family_weight':-.75})
    # Prefer a physically new, authored option before testing equivalent spelling of a lower-ranked plan.
    pool=[v for k,v in full.items() if k not in seen|tested and k!=original]
    ordered=sorted(pool,key=lambda o:(o['family_weight'],abs(len(o['text'].split())-len(original.split())),o['text']))
    opts=[];uses=defaultdict(int)
    for o in ordered:
        if uses[o['source']]>=3:continue
        uses[o['source']]+=1;opts.append(o)
        if len(opts)>=9:break
    if not opts:return False
    p=root/t/f'{len(have):02d}';write(p/'batch.json',dict(token=t,options=opts,source_geometry=str(DATA/'exact-boundaries'/f'{t}.json'),
           previous_best_depth_m=old if not history else min(old,min(q[0] for q in history))))
    (p/'native-tree').touch();write(DATA/'screen-incoming'/f'cornerbeam-{time.time_ns()}-{t}-{len(have)}.json',str(p));return True
def main():
    engine();root=DATA/'screen/corner-beam';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for f in root.glob('*/*/screen-scores.json'):promote(f.parent,f.parent.parent.name,done)
        queued=len(list((DATA/'screen-incoming').glob('cornerbeam-*.json')))
        if queued<5:
            ranks=[]
            for q in (DATA/'near-corners').glob('*.json'):
                for depth,t,when,corner,shift,travel in read(q):
                    if t in done or when<=.3 or travel<.1:continue
                    count=len(list((root/t).glob('*/batch.json')))
                    ranks.append((count,depth,t))
            for count,depth,t in sorted(ranks):
                if queued>=8:break
                if build(root,t,fixed(DATA/'exact-boundaries'/f'{t}.json')):queued+=1
        time.sleep(12)
if __name__=='__main__':
    with exclusive(DATA/'corner-beam.lock',wait=True):main()
