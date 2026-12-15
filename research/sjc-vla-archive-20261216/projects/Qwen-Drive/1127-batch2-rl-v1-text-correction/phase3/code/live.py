"""Read only newly committed scoring receipts listed by the supervisor on each refresh."""
from collections import Counter
from base import *

def refresh():
    log=WORK3/'service.log'
    snapshot=WORK3/'live.json'
    state=read(snapshot) if snapshot.exists() else {'position':0,'candidates':{},'touched':0}
    with log.open('rb') as f:
        f.seek(state['position'])
        while True:
            line=f.readline()
            if not line or not line.endswith(b'\n'):break
            state['position']=f.tell()
            p=Path(line.decode('utf8',errors='replace').strip())
            if not str(p).startswith(str(WORK3/'jobs')+'/') or not p.name.isdigit():continue
            d=read(p/'decision.json');t=p.parent.name
            q=state['candidates'].setdefault(t,{'tested':0,'best_safe':0,'accepted':False})
            q['tested']+=1
            q['accepted']|=d['accepted']
            if d['safe']: q['best_safe']=max(q['best_safe'],d['mean'])
            state['touched']+=1
    write(snapshot,state)
    prior={t for t,r in read(WORK3/'history.json').items() if any(x['accepted'] for x in r['options'])}
    current={t for t,r in state['candidates'].items() if r['accepted']}
    print('trials logged',state['touched'],'scenes tried',len(state['candidates']),'passing historical/new union',len(prior|current),
          'pending',len(list((WORK3/'incoming').glob('*.json'))),flush=True)
if __name__=='__main__':refresh()
