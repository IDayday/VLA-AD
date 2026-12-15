from criteria import *

def collect():
    history={}
    old=read(OLD/'acceptance.json')
    partial=ROOT.parent/'phase2/work/jobs'
    for row in old['rows']:
        t=row['token'];opts=[]
        original_main=original(case(t))
        seen=set()
        if row['label'] in ('A1','A2'):
            for p in sorted((OLD/'requests'/t).glob('*/decision.json')):
                v=read(p)
                if len(v.get('seeds',[]))!=3:continue
                turn=read(p.parent/f'{MAIN_SEED}.inference.json')
                if turn['assistant_text'] in seen:continue
                seen.add(turn['assistant_text'])
                scores={str(s):r['metrics'] for s,r in zip(v['seeds'],v['rows'])}
                opts.append({'path':str(p.parent),'format':'v1',**evaluate(scores,case(t)['scores']),'style':style(original_main,turn)})
            for name in ('target','free1','free2','guided1','guided2','previous_main_fail'):
                folder=partial/t/name
                if not (folder/'score.json').is_file():continue
                v=read(folder/'score.json'); turn=read(folder/'inference.json')['runs'][str(MAIN_SEED)]
                if turn['assistant_text'] in seen:continue
                seen.add(turn['assistant_text'])
                opts.append({'path':str(folder),'format':'v2',**evaluate({k:r['metrics'] for k,r in v['runs'].items()},case(t)['scores']),'style':style(original_main,turn)})
        history[t]={'label':row['label'],'review_path':str(OLD/row['review_path']),'options':opts}
    write(WORK3/'history.json',history)

if __name__=='__main__':collect()
