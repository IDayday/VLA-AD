"""Select meaning-preserving, equal-length native-token variants of already verified driving decisions."""
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
import re,time
from tokenizers import Tokenizer
from state import DATA,STAGE,WORK3,read,write,submit,exclusive,original,case
from criteria import sentences
from card_search import lower_initial
from screen_search import key
EQUIVALENT=(('traffic light','traffic signal'),('left-hand','left'),('right-hand','right'),
    ('as soon as','once'),('in advance of','before'),('prior to','before'),('come to a stop','stop'),
    ('come to a full stop','stop completely'),('come to a complete stop','stop completely'),
    ('keep clear of','stay clear of'),('steer clear of','keep clear of'),('in order to','to'),
    ('as it moves','as it proceeds'),('creep forward','creep ahead'),('slowly','at low speed'),
    ('continue to brake','keep braking'),('continue braking','keep braking'),
    ('while keeping','keeping'),('while leaving','leaving'),('while maintaining','maintaining'),
    ('the car ahead','the lead car'),('the vehicle ahead','the lead vehicle'),('keep the wheels straight','hold the wheels straight'),
    ('leave room','leave space'),('through the right bend','around the right bend'),('through the left bend','around the left bend'),
    ('the bend straightens','the road straightens'),('clearance from','room from'),('maintain speed','hold speed'))
def variants(text):
    out=set();pieces=re.split(r'(?<=[.!?])\s+',text)
    if len(pieces)==2 and pieces[0].endswith('.') and re.match(r'^(Keep|Stay|Hold|Leave|Allow|Maintain|Wait|Give|Follow|Take|Brake|Steer|Ease|Turn|Yield|Continue)\b',pieces[1]):
        out.add(pieces[0][:-1]+' and '+lower_initial(pieces[1]))
    for left,right in EQUIVALENT:
        for a,b in [(left,right),(right,left)]:
            m=re.search(r'(?<![\w-])'+re.escape(a)+r'(?![\w-])',text,re.I)
            if not m:continue
            replacement=b[0].upper()+b[1:] if text[m.start()].isupper() else b
            val=text[:m.start()]+replacement+text[m.end():]
            if not re.search(r'\b(\w+)[\s-]+\1\b',val,re.I):out.add(val)
    return out
def propose(t,p,tok):
    old=p['chosen']['style'];baseline=original(case(t));n=len(baseline['closed_assistant_token_ids'])-len(baseline['turn_ending_token_ids'])
    prefix=baseline['assistant_text'][:-len(old['original'])];seeds=[old['corrected']]
    cf=DATA/'compact'/f'{t}.json'
    if cf.exists():seeds+=read(cf).get('texts',[])
    seen=set(seeds);front=set(seeds)
    for _ in range(2):
        wave={y for src in front for y in variants(src)}-seen;seen.update(wave);front=wave
    candidates=[v for v in seen if v not in (old['original'],old['corrected']) and sentences(v)==sentences(old['original']) and len(tok.encode(prefix+v,add_special_tokens=False).ids)==n]
    return [dict(text=v,key=key(v),construction='equal_length_native_sentence') for v in sorted(candidates,key=lambda v:-SequenceMatcher(None,v,old['original'],autojunk=False).ratio())[:7]]
def main():
    tok=Tokenizer.from_file(str(STAGE.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    root=DATA/'screen/style-match';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        A=read(DATA/'accepted-pairs.json')
        for f in root.glob('*/screen-scores.json'):
            dest=f.parent/'promotion.json'
            if dest.exists():continue
            t=f.parent.name;b=read(f.with_name('batch.json'));r=read(f)['results'];req=[]
            if t in A and not A[t]['matched_for_intervention']:
                for o in [o for o in b['options'] if r[o['key']]['accepted']][:2]:
                    p=DATA/'style-screen-proposals'/t/f'{o["key"]}.json'
                    write(p,dict(token=t,text=o['text'],parent=b['parent'],method='equal_length_review',strategy='保持经独立核对的核心动作和空间条件，核对重新措辞后的原生token数和句数。',
                                 evidence=b['evidence']))
                    try:req.append(submit(t,p))
                    except ValueError as e:
                        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
            write(dest,{'official_requests':req})
        waiting=len(list((DATA/'screen-incoming').glob('stylematch-*.json')))
        if waiting<2:
            seq=sorted([(abs(p['chosen']['style']['sentence_delta']),abs(p['chosen']['style']['token_delta']),t,p) for t,p in A.items() if p['chosen']['format']=='v4' and not p['matched_for_intervention']])
            for _,_,t,p in seq:
                d=root/t
                if (d/'batch.json').exists() or (d/'skip').exists():continue
                opts=propose(t,p,tok)
                if not opts:d.mkdir(exist_ok=True);(d/'skip').touch();continue
                q=read(Path(p['review']))
                write(d/'batch.json',dict(token=t,parent=p['chosen']['path'],options=opts,evidence=q['evidence']))
                (d/'native-tree').touch();write(DATA/'screen-incoming'/f'stylematch-{time.time_ns()}-{t}.json',str(d))
                waiting+=1
                if waiting>=2:break
        time.sleep(20)
if __name__=='__main__':
    with exclusive(DATA/'style-screen.lock',wait=True):main()
