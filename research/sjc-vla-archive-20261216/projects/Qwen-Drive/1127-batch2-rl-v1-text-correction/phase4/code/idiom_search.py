"""Try native maneuver idioms while keeping the scene-specific object, condition and rest of the authored text intact."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,re,time
from state import DATA,read,write,submit,exclusive
from screen_search import key,acceptance_state
from sequence_search import sentences

RULES=[
 ('slow_to_stop',r'^(?:Brake|Slow(?: down)?|Decelerate) (?:gently |steadily |smoothly )?to (?:a (?:full |complete )?stop|a standstill|stop)\b','Decelerate to stop'),
 ('slow_to_stop',r'^(?:Come|Roll) to (?:a (?:complete |full )?stop|a standstill)\b','Decelerate to stop'),
 ('slow_to_stop',r'^Stop(?= (?:at |behind |before |short of |for |in front of ))','Decelerate to stop'),
 ('slow_to_stop',r'^Brake and stop(?= (?:at |behind |before |short of |for ))','Decelerate to stop'),
 ('slow_following',r'^(?:Ease off|Brake gently|Slow down|Reduce speed) to (?:follow|match)\b','Decelerate to follow'),
 ('reduce_or_yield',r'^(?:Reduce speed|Brake gently|Ease off|Slow down)(?= for the\b)','Decelerate'),
 ('reduce_or_yield',r'^(?:Give way to|Wait for)(?= the\b)','Yield to'),
 ('hold_pace',r'^(?:Keep|Hold|Maintain) (?:your |the |a )?(?:current|steady|constant) (?:speed|pace)\b','Maintain speed'),
 ('hold_pace',r'^(?:Hold|Keep) speed (?:steady|constant)\b','Maintain speed'),
 ('grow_pace',r'^(?:Build|Increase) speed (?:gradually|gently)\b','Accelerate gently'),
 ('grow_pace',r'^Ease onto the accelerator\b','Accelerate gently'),
 ('nudge_left',r'^(?:Steer|Move|Shift|Guide the car) (?:slightly |gently |a little )left\b','Nudge left'),
 ('nudge_right',r'^(?:Steer|Move|Shift|Guide the car) (?:slightly |gently |a little )right\b','Nudge right'),
 ('continue_straight',r'^(?:Continue|Carry on|Drive) straight\b','Proceed straight'),
 ('turn_left',r'^(?:Make|Take) (?:the |a )left turn\b','Turn left'),
 ('turn_right',r'^(?:Make|Take) (?:the |a )right turn\b','Turn right')]
def sources(t):
    bank=[]
    for folder in ('robust-language','corner-language','idiom-language'):
        for f in (DATA/folder/t).glob('*.json'):
            o=read(f)
            if isinstance(o.get('text'),str) and o.get('evidence'):bank.append((f,o['evidence'],o['text']))
    for typ,field in [('cards','actions'),('control-language','texts')]:
        f=DATA/typ/f'{t}.json'
        if f.exists():
            o=read(f)
            if isinstance(o.get(field),list) and o.get('evidence'):
                bank.extend((f,o['evidence'],v) for v in o[field] if isinstance(v,str))
    f=DATA/'sequences'/f'{t}.json'
    if f.exists():
        o=read(f)
        for a in sentences(o):
            if a['construction'] in ('concurrent_controls_then_release','first_action_then_release'):bank.append((f,o['evidence'],a['text']))
    return bank
def choose(t,guide):
    opts={};ego=guide['input_ego_mps']
    for f,ev,txt in sources(t):
        if len(txt.split())>65:continue
        for family,pattern,new in RULES:
            if family not in guide['families'] or (family=='slow_to_stop' and ego<.4):continue
            # Yield and waiting are not interchangeable when stopping until a gate is essential.
            if pattern.startswith('^(?:Give way to|Wait for)') and txt.lower().startswith('wait for'):continue
            m=re.search(pattern,txt,re.I)
            if not m:continue
            val=txt[:m.start()]+new+txt[m.end():]
            if val==txt or re.search(r'\b(\w+)[\s-]+\1\b',val,re.I):continue
            if 'to follow' in new and re.search(r'^\s*(?:the )?(?:pace|speed)\b',txt[m.end():],re.I):continue
            refs=guide['families'][family];ref=next((r for r in refs if new.lower().startswith(r['phrase']) or r['phrase'].startswith(new.lower())),refs[0])
            opts[val]=dict(text=val,key=key(val),source=str(f),source_hash=key(json.dumps(read(f),sort_keys=True,ensure_ascii=False)),evidence=ev,semantic_class=family,
                           parent_text=txt,native_phrase=ref['phrase'],training_evidence=ref)
    return sorted(opts.values(),key=lambda o:(abs(len(o['text'].split())-len(guide['original'].split())),-o['training_evidence']['logs']))
def official(t,o,p):
    f=DATA/'idiom-auto-proposals'/t/f'{o["key"]}.json'
    write(f,dict(token=t,text=o['text'],method='native_idiom_replay',parent=o['source'],evidence=o['evidence'],
                 strategy='保留本场行动对象和安全约束，以多个安全TRAIN日志中的原生动作句法表达同一有根据的驾驶行为。',
                 native_phrase=o['native_phrase'],matched_training_example=o['training_evidence']['example'],former_text=o['parent_text']))
    try:return submit(t,f)
    except ValueError as e:
        if 'duplicate' not in str(e) and 'target reached' not in str(e):raise
        return str(e)
def main():
    root=DATA/'screen/idiom';root.mkdir(exist_ok=True)
    while not (DATA/'target-reached').exists() and not (DATA/'stop-screen-search').exists():
        done,l=acceptance_state();done.update(read(DATA/'accepted-pairs.json'))
        for f in root.glob('*/screen-scores.json'):
            p=f.parent;t=p.name;end=p/'promotion.json'
            if end.exists():continue
            z=read(f)['results'];sent=[]
            if t not in done:
                for o in [x for x in read(p/'batch.json')['options'] if z[x['key']]['accepted']][:3]:
                    if key(json.dumps(read(Path(o['source'])),sort_keys=True,ensure_ascii=False))==o['source_hash']:sent.append(official(t,o,p))
            write(end,{'formal_requests':sent})
        q=len(list((DATA/'screen-incoming').glob('idiom-*.json')));direct=len(list((DATA/'incoming').glob('*.json')))<150
        if q<5:
            best={}
            for k,v in l['runs'].items():
                t=k.split('/')[0]
                if t not in done and v['safe'] and (DATA/'idiom-guides'/f'{t}.json').exists() and not (root/t/'outcome.json').exists():best[t]=max(best.get(t,0.),v['mean'])
            for t in sorted(best,key=lambda s:-best[s])[:24]:
                dest=root/t;opts=choose(t,read(DATA/'idiom-guides'/f'{t}.json'));job=None
                if opts:
                    if direct:job=official(t,opts[0],dest)
                    left=opts[1:] if direct else opts
                    if left:
                        write(dest/'batch.json',{'token':t,'options':left[:8]});(dest/'native-tree').touch()
                        write(DATA/'screen-incoming'/f'idiom-{time.time_ns()}-{t}.json',str(dest));q+=1
                write(dest/'outcome.json',{'direct':job,'natural_candidates':len(opts)})
                if q>=7:break
        time.sleep(15)
if __name__=='__main__':
    with exclusive(DATA/'idiom-search.lock',wait=True):main()
