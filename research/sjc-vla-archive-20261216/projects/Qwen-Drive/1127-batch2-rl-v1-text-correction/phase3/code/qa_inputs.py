"""Export the exact current best passing wording for semantic reinspection."""
from base import *
from summary import select
def refresh():
    history=read(WORK3/'history.json')
    prior={t for t,v in history.items() if any(o['accepted'] for o in v['options'])}
    live=read(WORK3/'live.json')['candidates']
    pool=prior|{t for t,v in live.items() if v['accepted']}
    rows={}
    for i in range(1,9):
        for t in set(read(WORK3/'assignments'/f'{i}.json')) & pool:
            p=WORK3/'reviews'/str(i)/f'{t}.json'
            for dst in ('specialist','spot-final'):
                new=WORK3/'audit'/dst/f'{t}.json'
                if new.exists():p=new
            if not p.exists():continue
            review=read(p)
            best,*_=select(t,review,history)
            if best:
                rows[t]=dict(group=i,token=t,label=review['label'],evidence=review['evidence'],original=best['style']['original'],
                             corrected=best['style']['corrected'],path=best['path'],mean=best['mean'],style=best['style'])
    write(WORK3/'audit/current-passing.json',rows);print('style queue',len(rows))
if __name__=='__main__':refresh()
