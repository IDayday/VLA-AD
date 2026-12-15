"""Foreground read-only event waiter with first-5min scientific content checks."""
from b22_common_v1 import *
import math
POOL=Path('/mnt/workspace/compute-pool/pools/main')
STATE=ROOT/'resources/event_watcher_v1';STATE.mkdir(exist_ok=True)

def emit(name,data,key):
    save(STATE/(key+'.json'),dict(event=name,time=stamp(),data=data))
    print(json.dumps(dict(event=name,time=stamp(),data=data)),flush=True)

def main():
    while True:
        for path in sorted((ROOT/'resources/submissions').glob('*.json')):
            ident=path.stem;result=POOL/'results'/(ident+'.json');invalid=POOL/'invalid'/(ident+'.json')
            if invalid.exists():emit('B22_INVALID_TASK',dict(task=ident,details=read(invalid)),ident+'_INVALID');return 2
            if result.exists():
                d=read(result)
                if d['status']!='COMPLETE':emit('B22_TASK_ATTENTION',dict(task=ident,details=d),ident+'_FAILED');return 2
                marker=STATE/(ident+'_COMPLETE.json')
                if not marker.exists():emit('B22_STAGE_COMPLETE',dict(task=ident),ident+'_COMPLETE');return 0
            started=POOL/'claims'/ident/'STARTED.json'
            if not started.exists() or result.exists():continue
            age=time.time()-datetime.datetime.fromisoformat(read(started)['time']).timestamp()
            marker=STATE/(ident+'_EARLY_CONTENT.json')
            if age<300 or marker.exists():continue
            task=read(POOL/'tasks'/(ident+'.json'));args=task['argv']
            if '--group' not in args:continue
            group=args[args.index('--group')+1]
            if 'cold_' in ident and 'formal' in ident:
                import numpy as np
                folder=ROOT/'cold_start'/group/'formal';checked=[]
                for rank in [0,1,16,17]:
                    base=folder/f'rank{rank:03d}';commit=base/'COMMITTED.json'
                    if not commit.exists():continue
                    c=read(commit);assert c['rows']>0
                    z=np.load(base/'z.npy',mmap_mode='r');aux=np.load(base/'aux.npy',mmap_mode='r')
                    assert np.isfinite(z[0]).all() and np.isfinite(aux[0]).all()
                    assert group.endswith('BAL')==(base/'Base_S0.npy').exists()
                    checked.append(dict(rank=rank,committed=c['rows'],first_index=c['indices_prefix'][0]))
                assert checked,('no_committed_cold_prefix_after_five_minutes',ident)
                emit('B22_COLD_EARLY_CONTENT_PASS',dict(task=ident,age_seconds=age,checked=checked),ident+'_EARLY_CONTENT');return 0
            if 'pilot_train' in ident:
                trial=args[args.index('--trial')+1];folder=ROOT/'runs'/group/trial/'pilot'
                v=read(folder/'LIVE.json');assert v['update']>0 and math.isfinite(v['latest_loss']) and math.isfinite(v['last_gradient'])
                initialization=read(folder/'attempts'/ident/'INITIALIZATION.json')
                assert initialization['manifest']['trainable_parameters']==33739011 and initialization['original_or_own_checkpoint_only']
                lines=(folder/'attempts'/ident/'rank00_EXPOSURE.jsonl').read_text().splitlines()[:4]
                allowed=set(read(ROOT/'manifests/DATA_V2.json')['indices']['TRAIN'])
                assert lines and all(set(json.loads(line)['indices']).issubset(allowed) for line in lines)
                emit('B22_TRAIN_EARLY_CONTENT_PASS',dict(task=ident,live=v,only_TRAIN_exposure_checked=True),ident+'_EARLY_CONTENT');return 0
        time.sleep(30)

if __name__=='__main__':raise SystemExit(main())
