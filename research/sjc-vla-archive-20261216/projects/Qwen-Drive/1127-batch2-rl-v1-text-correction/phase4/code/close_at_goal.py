"""Drain admitted work when the requested number of distinct independently approved scenes is reached."""
import time
from datetime import datetime,timezone
from pathlib import Path
from state import DATA,read,write,exclusive,retry_io

def clock():
    return datetime.now(timezone.utc).isoformat()

def main():
    goal=read(DATA/'policy.json')['target_unique_scenes']
    while True:
        if (DATA/'target-reached').exists() and read(DATA/'status.json')['verified']>=goal:
            pairs=read(DATA/'accepted-pairs.json')
            if len(pairs)>=goal:break
        time.sleep(2)
    if not (DATA/'threshold-snapshot.json').exists():
        write(DATA/'threshold-snapshot.json',{'time_utc':clock(),'goal':goal,'selected':{t:p['chosen']['path'] for t,p in pairs.items()}})
    for signal in ('rotate','stop','end-reconcile','end-priority','end-screen-priority'):
        (DATA/signal).touch()
    # The service holds the lock while draining all tasks admitted to its pools.
    with exclusive(DATA/'service.lock',wait=True):
        with exclusive(DATA/'reconcile.lock',wait=True):
            deferred=[];offline=[];held={};done=[]
            for req in sorted((DATA/'jobs').glob('*/*/request.json')):
                p=req.parent
                k=f'{p.parent.name}/{p.name}'
                if not (p/'decision.json').is_file():
                    if (p/'inference.json').is_file():
                        from service import score
                        score(p)
                        offline.append(k)
                    else:
                        assert not any((p/n).exists() for n in ('error.json','scoring.json')),(p,'incomplete job with error or score')
                        write(p/'deferred.json',{'status':'deferred_at_target_before_inference','token':p.parent.name,'version':p.name})
                        deferred.append(k)
                        continue
                done.append(p)
            recorded=set((DATA/'service.log').read_text(errors='replace').splitlines())
            missing=[str(p) for p in done if str(p) not in recorded]
            if missing:
                with (DATA/'service.log').open('a') as f:
                    f.writelines(p+'\n' for p in missing)
            for q in ('incoming','rotation-hold','screen-incoming','screen-hold'):
                dest=DATA/'closeout-hold'/q
                markers=list((DATA/q).glob('*.json'))
                if markers:dest.mkdir(parents=True,exist_ok=True)
                for m in markers:m.replace(dest/m.name)
                held[q]=len(markers)
            write(DATA/'closeout.json',{'time_utc':clock(),'target':goal,'formal_scored':len(done),'deferred_before_inference':deferred,'completed_scoring_only':offline,'parked_queue_markers':held,'service_lock_acquired':True})
            print('Closed official queue',len(done),'deferred',len(deferred),held,flush=True)

if __name__=='__main__':
    retry_io(main)
