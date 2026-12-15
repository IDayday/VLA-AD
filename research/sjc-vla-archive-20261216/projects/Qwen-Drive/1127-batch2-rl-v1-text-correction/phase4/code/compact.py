"""Select short, faithful variants of already verified pairs for the representation cohort."""
from tokenizers import Tokenizer
from state import DATA,WORK3,STAGE,read,write,submit,exclusive,original,case
from criteria import sentences
from screen_search import key,submitted
import time
def main():
    tok=Tokenizer.from_file(str(STAGE.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    while not (DATA/'target-reached').exists() and not (DATA/'stop-card-search').exists():
        pairs=read(DATA/'accepted-pairs.json');roster=read(DATA/'roster.json')
        for f in (DATA/'compact').glob('*.json'):
            t=f.stem
            if t not in pairs or t not in roster:continue
            req=read(f);candidate=pairs[t]['chosen'];old=candidate['style']
            baseline=(abs(old['sentence_delta']),abs(old['token_delta']))
            if baseline==(0,0):continue
            ready=read(WORK3/'evidence'/t/'ready.json');prefix=ready['assistant_text'][:-len(ready['reasoning'])]
            # Derive the actual native length from a verified scored turn, not retokenization of the original text.
            run=original(case(t));n=len(run['closed_assistant_token_ids'])-len(run['turn_ending_token_ids'])
            tried=submitted(t)
            choices=[]
            for text in req['texts']:
                if text in tried or text==old['original']:continue
                gap=(abs(sentences(text)-sentences(old['original'])),abs(len(tok.encode(prefix+text,add_special_tokens=False).ids)-n))
                if gap<baseline:choices.append((gap,text))
            for gap,text in sorted(choices)[:2]:
                p=DATA/'compact-proposals'/t/f'{key(text)}.json'
                write(p,dict(token=t,text=text,method='style_matched',strategy='在独立通过的意图和观测约束上，缩小原校正文的句数和长度差',evidence=req['evidence'],parent=req['parent']))
                try:submit(t,p)
                except ValueError as exc:
                    if 'duplicate' not in str(exc) and 'target reached' not in str(exc):raise
        time.sleep(30)
if __name__=='__main__':
    with exclusive(DATA/'compact.lock',wait=True):main()
