"""Conservative single-sentence phrasing search around an already validated action."""
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
import re
from base import *
from jobs import submit
from tokenizers import Tokenizer

# Preserve actor, action, polarity, road references and temporal conditions.
PHRASES=(("come to a complete stop","stop"),("come to a full stop","stop"),
         ("come to a stop","stop"),("brake to a full stop","brake to a stop"),
         ("in order to","to"),("until the way is clear","until the way clears"),
         ("the vehicle in front of you","the vehicle ahead"),("the vehicle in front","the lead vehicle"),
         ("the vehicle ahead of you","the vehicle ahead"),("in the current lane","in this lane"),
         ("within the current lane","within this lane"),("the vehicle ahead","the lead vehicle"),
         ("prior to","before"),("the right-hand side","the right side"),("the left-hand side","the left side"),
         ("on the right side of","to the right of"),("on the left side of","to the left of"),
         ("in front of the crosswalk","before the crosswalk"),("at a steady speed","at steady speed"),
         ("at a low speed","slowly"),("continue to follow","follow"),("continue following","follow"),
         ("keep following","follow"),("the stopped vehicle","the stationary vehicle"),
         ("the stationary vehicle","the stopped vehicle"),("the stopped car","the stationary car"),
         ("a safe distance from","clearance from"),("staying within","remaining within"),
         ("keep clear of","stay clear of"),("slow down","reduce speed"),
         ("reduce speed","slow down"),("maintain speed","hold speed"),
         ("maintain speed","maintain the current speed"),("hold speed","hold the current speed"),
         ("proceed straight","continue straight"),("proceed straight","continue straight ahead"),
         ("brake to a stop","come to a stop"),("once clear","once the way is clear"),
         ("before turning left","before making the left turn"),("before turning right","before making the right turn"),
         ("keep left","stay left"),("keep right","stay right"),("in this lane","in the current lane"),
         ("follow the road","follow the roadway"),("follow the lead vehicle","follow the vehicle ahead"))

def variants(text):
    result={text}; wave={text}
    for _ in range(2):
        fresh=set()
        for s in wave:
            for a,b in PHRASES:
                pat=r"\b"+a+r"\b"
                m=re.search(pat,s,re.I)
                if m:
                    word=b[0].upper()+b[1:] if m[0][0].isupper() else b
                    new=s[:m.start()]+word+s[m.end():]
                    if new not in result:fresh.add(new)
        result.update(fresh);wave=fresh
    return result-{text}

def main():
    tk=Tokenizer.from_file(str(ROOT.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    cnt=0
    for x in read(WORK3/'verified-examples.json'):
        t=x['token']; p=WORK3/'jobs'/t
        if (p/'43/request.json').is_file():continue
        original_turn=original(case(t)); prefix=original_turn['assistant_text'][:-len(original_turn['reasoning'])]
        n=len(original_turn['closed_assistant_token_ids'])-len(original_turn['turn_ending_token_ids'])
        delta=lambda text:abs(len(tk.encode(prefix+text,add_special_tokens=False).ids)-n)
        text=x['corrected'];gap=delta(text)
        if not gap:continue
        existing={read(f)['proposal']['text'] for f in p.glob('*/request.json')}
        pool=[s for s in variants(text) if delta(s)<gap and s not in existing and s!=x['original']]
        if not pool:continue
        ranking=sorted(pool,key=lambda s:(delta(s),-SequenceMatcher(None,s,text,autojunk=False).ratio(),s))
        for i,s in enumerate(ranking[:2],43):
            f=WORK3/'style-proposals'/t/f'{i}.json'
            write(f,{'token':t,'text':s,'strategy':'同一已验证驾驶行为的近原长度自然表达','parent':x['path'],
                     'evidence':'沿用已验收父文本的场景事实、行动及生效条件，仅替换等义词组。'})
            submit(t,i,f);cnt+=1
    print('Submitted',cnt,'style-matched candidates',flush=True)

if __name__=='__main__':main()
