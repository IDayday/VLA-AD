"""Audit actual reviewer completion before publication."""
from base import *
from summary import select
from collections import Counter
def main():
    h=read(WORK3/'history.json'); records={};todo={}
    for i in range(1,9):
        counts=Counter();missing=[]
        for t in read(WORK3/'assignments'/f'{i}.json'):
            p=WORK3/'reviews'/str(i)/f'{t}.json'
            for f in (WORK3/'audit/specialist'/f'{t}.json',WORK3/'audit/spot-final'/f'{t}.json'):
                if f.exists():p=f
            if not p.exists():missing.append((t,'classification'));continue
            row=read(p);lab=row.get('label')
            if not lab or not row.get('evidence'):missing.append((t,'invalid classification'));continue
            counts[lab]+=1
            if lab not in ('A1','A2'):continue
            best,opts,n,pending,errors=select(t,row,h)
            if best:counts['passed']+=1
            if pending:counts['pending']+=pending
            if errors:missing.append((t,'error'))
            if not best and not row.get('stop_reason'):missing.append((t,'stop_reason'))
            if not opts and not pending:missing.append((t,'no action'))
        print(i,dict(counts),'needs attention',len(missing),flush=True)
        records[str(i)]=counts;todo[str(i)]=missing
    write(WORK3/'checkpoint.json',{'groups':records,'open':todo})
if __name__=='__main__':main()
