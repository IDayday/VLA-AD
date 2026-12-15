"""Propose nearby validated strategies for the owning reviewer to vet locally."""
from collections import defaultdict
import re
from base import *
from jobs import submit

def words(s):
    return set(re.findall(r"[a-z]+",s.lower()))

def neighbors():
    catalog=read(WORK3/'verified-examples.json');groups=defaultdict(list)
    for x in catalog:groups[x['log']].append(x)
    known={r['token'] for r in catalog}
    count=0
    for file in (WORK3/'reviews').glob('[1-8]/????????????????.json'):
        r=read(file);t=r['token']
        if t in known or r.get('label') not in ('A1','A2'):continue
        c=case(t);q=c['query']; options=[]
        for x in groups[c['scoring']['log_name']]:
            xt=x['token'];other=case(xt)['query']
            distance=abs(other['frame_index']-q['frame_index'])
            if distance>18 or distance==0 or x['navigation']!=read(WORK3/'evidence'/t/'ready.json')['input']['navigation']:continue
            score=len(words(x['original'])&words(original(c)['reasoning']))/max(1,len(words(x['original'])|words(original(c)['reasoning'])))
            if score<.30 and distance>5:continue
            options.append((distance,-score,x['corrected'],xt))
        out=[]
        for diff,_,text,source in sorted(options):
            if text in {v['text'] for v in out}:continue
            out.append(dict(source_token=source,frame_gap=diff,text=text))
            if len(out)>=3:break
        if out:
            write(WORK3/'neighbors'/f'{t}.json',out);count+=1
    print('Reviewed A scenes with nearby verified suggestions',count)
if __name__=='__main__':neighbors()
