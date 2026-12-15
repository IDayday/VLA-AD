"""Small, separate DSW input sensitivity check. No modifications to imported files."""
from base import *
from collections import defaultdict
import time
def choose():
    facts=read(DATA/'motion.json')
    roster=read(DATA/'roster.json')
    key=lambda x:sha(('hint42:'+x).encode())
    picked=[]
    for direction in ['up','down']:
        eligible=[x['token'] for x in facts.values() if x['group']=='B' and x['trend']==direction]
        picked.extend(sorted(eligible,key=key)[:12])
    pairs=defaultdict(list)
    for x in facts.values():
        if x['group']=='C':pairs[x['parent']].append(x)
    def correct(x):
        return x['nav']==1 and abs(x['road_delta'])<6 and abs(x['yaw0'])>=6 and abs(x['yaw4'])<abs(x['yaw0'])-3
    parents=sorted(pairs,key=lambda p:(-sum(map(correct,pairs[p])),key(p)))
    for p in parents[:4]:
        picked.extend(x['token'] for x in pairs[p])
    assert len(set(picked))==32
    select={r['token']:r for r in roster}
    rows=[]
    for token in picked:
        x=facts[token]
        speed=', '.join(f'{v:.1f}' for v in x['speeds'][::2])
        prompt=(f"Explain only the next 4.0 seconds. Ego speeds at 0, 1, 2, 3, 4 s in m/s: {speed}. "
                f"Heading error relative to the route (positive left) changes from {x['yaw0']:.1f} to {x['yaw4']:.1f} degrees. "
                f"Lateral offset (positive left) changes from {x['lat0']:.1f} to {x['lat4']:.1f} m. "
                "Distinguish lane correction from turning. Start chain_of_causation with the actual speed action. "
                "Use only visible evidence for its cause. ")
        rows.append(dict(**select[token],hint=prompt))
    dump(DATA/'hint.json',rows)
    print('frozen',len(rows),'paired corrections',sum(all(map(correct,pairs[p])) for p in parents[:4]))
def run():
    import torch
    from label4 import load_model,adapt,text_tasks,prep,emit
    torch.set_num_threads(1)
    rows=read(DATA/'hint.json')
    out=WORK/'hint';out.mkdir(exist_ok=True)
    t=time.monotonic()
    model=load_model()
    adapt(model)
    original=text_tasks.build_text_task_messages
    n=bad=consecutive=0
    for row in rows:
        path=out/(row['token']+'.json')
        def messages(*args,**kwargs):
            value=original(*args,**kwargs)
            last=value[-1]['content'][-1]
            assert last['type']=='text' and 'JSON' in last['text']
            last['text']=row['hint']+last['text']
            return value
        if not path.exists():
            text_tasks.build_text_task_messages=messages
            try:payload=prep(model,row)
            finally:text_tasks.build_text_task_messages=original
            d=emit(model,row,payload)
            dump(path,d)
        else:d=read(path)
        n+=1
        bad+=int('error' in d)
        consecutive=consecutive+1 if 'error' in d else 0
        info=dict(n=n,total=len(rows),failed=bad,elapsed=time.monotonic()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30,stopped=consecutive>=3)
        dump(REC/'hint.json',info)
        if n%4==0 or bad:print(info)
        if consecutive>=3:break
if __name__=='__main__':
    import sys
    (choose if sys.argv[1]=='select' else run)()
