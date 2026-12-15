"""On the original scene, complete action stems selected for their measured response to the case's physical constraint."""
from pathlib import Path
from collections import Counter
import re,time
from state import DATA,read,write,submit,exclusive
from screen_search import key,acceptance_state
from native_actions import make as native_options

START=re.compile(r'^(?:Slow|Brake|Ease|Stop|Yield|Wait|Maintain|Nudge|Creep|Steer|Stay|Hold|Turn|Decelerate|Allow|Roll|Come|Enter|Follow|Keep|Leave|Give|Continue|Proceed|Drive|Take|Reduce|Begin|Build|Avoid|Let|Move|Pause|Bring|Guide|Approach|Set|Aim)\b',re.I)
def stems(text):
    out=[]
    for sentence in re.split(r'(?<=[.!?])\s+',text):
        sentence=sentence.strip().strip('.')
        if ', so ' in sentence:sentence=sentence.split(', so ',1)[1]
        if not START.match(sentence):continue
        # Prime only immediate maneuvers. A later release cannot be stripped of its condition and treated as the current action.
        phrase=re.split(r'\s+(?:then|once|until|while|because)\b|[;,.]',sentence,maxsplit=1,flags=re.I)[0]
        w=phrase.strip().split()
        if len(w)<3:return []
        if len(w)<=16:out.append(' '.join(w))
        if len(w)>7:
            stop=min(11,len(w)-1)
            while stop>4 and w[stop-1].lower() in ('the','a','an','with','for','to','on','and','of','at','its'):stop-=1
            out.append(' '.join(w[:stop]))
        break
    return [s[0].upper()+s[1:] for s in out if s]
def promote(p,done):
    end=p/'promotion.json'
    if end.exists():return
    cfg=read(p/'writer.json');res=read(p/'screen-scores.json')['results'];t=cfg['token'];out=[]
    if t not in done:
        for o in [x for x in read(p/'batch.json')['options'] if res[x['key']]['accepted']][:3]:
            b=cfg['branches'][o['branch']];f=DATA/'guided-native-proposals'/t/f'{o["key"]}.json'
            write(f,dict(token=t,text=o['text'],method='response_guided_native_text',parent=cfg['model_based_parent'],
                 strategy='从真实多场景文本对照预测能改善该案风险的行动表达，再按原始相机与导航续写自然驾驶决策。',evidence=b['source_evidence'],
                 primed_action_stem=b['fragment'],source_text=b['action']))
            try:out.append(submit(t,f))
            except ValueError as exc:
                if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
    write(end,{'requests':out,'hits':sum(x['accepted'] for x in res.values())})
def main():
    root=DATA/'screen/guided-native';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,_=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for f in root.glob('*/screen-scores.json'):promote(f.parent,done)
        waiting=len(list((DATA/'screen-incoming').glob('guidednative-*.json')))
        if waiting<3 and len(list(root.glob('*/writer.json')))<72:
            candidates=list((DATA/'screen/pooled-rounds').glob('*/*/batch.json'))+list((DATA/'screen/pooled').glob('*/batch.json'))
            for file in candidates:
                b=read(file);t=b['token'];d=root/t
                if t in done or (d/'writer.json').exists() or (d/'skip').exists():continue
                base=native_options(t)
                if not base:continue
                existing={o['fragment'] for family in ('visual-writer','native-actions') if (DATA/'screen'/family/t/'writer.json').exists() for o in read(DATA/'screen'/family/t/'writer.json')['branches']}
                rows=[]
                for o in b['options']:
                    for frag in stems(o['text']):
                        if frag in existing:continue
                        rows.append({'fragment':frag,'action':o['text'],'source':o['source'],'source_evidence':o['evidence']});existing.add(frag)
                        break
                    if len(rows)>=5:break
                if not rows:d.mkdir(exist_ok=True);(d/'skip').touch();continue
                write(d/'writer.json',{**base,'branches':rows,'model_based_parent':str(file.parent)})
                write(d/'batch.json',{'token':t,'options':[]});(d/'visual-writer').touch()
                write(DATA/'screen-incoming'/f'guidednative-{time.time_ns()}-{t}.json',str(d));waiting+=1
                if waiting>=5:break
        time.sleep(18)
if __name__=='__main__':
    with exclusive(DATA/'guided-native.lock',wait=True):main()
