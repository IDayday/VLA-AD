"""Keep original phase-three receipts intact while applying the requested execution check."""
from state import DATA,WORK3,read
from pathlib import Path
CORE_ELIGIBLE={'aligned','partial_aligned'}

def legacy_sets():
    frozen=read(WORK3/'accepted-pairs.json');index=read(WORK3/'replay-index.json')
    accepted={};replay={};hold={};pending=[]
    for t,pair in frozen.items():
        entry=DATA/'core-audit'/f'{t}.json'
        if not entry.exists():
            pending.append(t);continue
        core=read(entry); verdict=core['verdict']
        assert core['token']==t and Path(core['path']).resolve()==Path(pair['chosen']['path']).resolve(), t
        assert core['original']==pair['chosen']['style']['original'] and core['corrected']==pair['chosen']['style']['corrected'],t
        assert core.get('by_seed') and core.get('evidence') and verdict in CORE_ELIGIBLE|{'opposed','uncertain'},t
        if verdict in CORE_ELIGIBLE:
            window=DATA/'window-audit'/f'{t}.json'
            evidence={'execution_alignment':verdict,'execution_review':str(entry)}
            if window.exists():
                w=read(window)
                if w['verdict'] in ('aligned','partial_aligned','supported'):
                    evidence['window_review']=str(window)
                    if w['verdict']=='aligned':evidence['execution_alignment']='aligned'
            accepted[t]={**pair,**evidence}
            replay[t]={**index[t],**evidence}
        else:
            hold[t]={'verdict':verdict,'review':str(entry),'previous':pair['chosen']['path']}
            restored=DATA/'legacy-restored'/f'{t}.json'
            if restored.exists():
                alt=read(restored)
                if alt.get('eligible'):
                    accepted[t]=alt['pair'];replay[t]=alt['replay']
    return accepted,replay,hold,pending
