"""One additional length-controlled rendering of a grounded best-scoring parent per unresolved scene."""
from base import *
from jobs import submit
from shorten import variants
from tokenizers import Tokenizer
from difflib import SequenceMatcher

def main():
    tokenizer=Tokenizer.from_file(str(ROOT.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    previous=read(WORK3/'history.json')
    live=read(WORK3/'live.json')['candidates']
    n=0
    for review in WORK3.glob('reviews/[1-8]/????????????????.json'):
        row=read(review); t=row['token']
        if (not str(row.get('label')).startswith('A') or live.get(t,{}).get('accepted') or
            any(o['accepted'] for o in previous.get(t,{}).get('options',[]))):continue
        if live.get(t,{}).get('tested',0)<2:continue
        dest=WORK3/'jobs'/t
        if (dest/'14/request.json').exists():continue
        seen=set(); parents=[]
        for f in dest.glob('*/request.json'):
            r=read(f);seen.add(r['proposal']['text'])
            d=f.with_name('decision.json')
            if d.exists() and int(f.parent.name)<12:
                v=read(d)
                if v['accepted']:break
                if v['safe'] and v['mean']>=.40:parents.append((v['mean'],f,r['proposal']))
        else:
            if not parents:continue
            c=case(t); old=original(c)
            prefix=old['assistant_text'][:-len(old['reasoning'])]
            length=len(old['closed_assistant_token_ids'])-len(old['turn_ending_token_ids'])
            def delta(txt):return abs(len(tokenizer.encode(prefix+txt,add_special_tokens=False).ids)-length)
            pool=[]
            for score,path,prop in sorted(parents,reverse=True)[:2]:
                for text in variants(prop['text'])-seen-{old['reasoning']}:
                    change=delta(text)
                    if change>min(2,delta(prop['text'])):continue
                    pool.append((change,-score,-SequenceMatcher(None,old['reasoning'],text).ratio(),text,str(path.parent),prop['evidence']))
            if pool:
                _,_,_,text,parent,evidence=min(pool)
                file=WORK3/'search-proposals'/t/'14.json'
                write(file,{'token':t,'text':text,'strategy':'近原文 token 长度，以最优安全稿为父本保持策略及场景约束',
                            'parent':parent,'evidence':evidence})
                submit(t,14,file);n+=1
    print('New matched-strategy challenge:',n)
if __name__=='__main__':main()
