"""Test brief current-action-only branches of already scene-grounded, multi-action proposals."""
import re
from base import *
from jobs import submit

def current_actions(text):
    # Only remove a subsequent release/movement instruction from a complete
    # stationary/yield action. Never drop a condition on moving through a conflict.
    out=[]
    lower=text.lower()
    if not re.match(r'^(stop|brake|wait|hold|yield|remain stopped|stay stopped|slow to a stop)\b',lower):
        return out
    parts=re.split(r'(?<=[.!?])\s+|,?\s+then\s+|,?\s+and then\s+',text,maxsplit=1,flags=re.I)
    if len(parts)==2:
        first=parts[0].removesuffix('.').rstrip(', ')
        if len(first.split())>=4 and re.search(r'\b(behind|before|for|at|until|to yield|ahead of)\b',first,re.I):
            out.append(first+'.')
    return out

def main():
    live=read(WORK3/'live.json')['candidates'];n=0
    for t,obs in live.items():
        if obs['accepted'] or obs['tested']<2 or obs['best_safe']<.45:continue
        folder=WORK3/'jobs'/t
        if (folder/'12/request.json').exists(): continue
        c=case(t); original_text=original(c)['reasoning']
        seen={original_text};options=[]
        for f in folder.glob('*/request.json'):
            req=read(f); prop=req['proposal'];seen.add(prop['text'])
            if not f.with_name('decision.json').exists() or int(f.parent.name)>=12: continue
            receipt=read(f.with_name('decision.json'))
            if receipt['accepted']:break
            for txt in current_actions(prop['text']):
                options.append((receipt['mean'],txt,str(f.parent),prop['evidence']))
        else:
            options=sorted((v for v in options if v[1] not in seen),reverse=True)
            if options:
                _,txt,parent,ev=options[0]; dest=WORK3/'search-proposals'/t/'12.json'
                write(dest,{'token':t,'text':txt,'parent':parent,'strategy':'保持经过人工取证的当前停车或让行策略，移去后续放行指令','evidence':ev})
                submit(t,12,dest);n+=1
    print('Grounded current-action-only trials:',n)
if __name__=='__main__':main()
