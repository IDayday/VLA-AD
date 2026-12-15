"""At five minutes inspect actual committed label/training content, then wait quietly."""
from s215_common_v1 import *
import numpy as np
EXTRA=ROOT/'S218_v2_component_alignment';POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    reviews=EXTRA/'scientific_reviews';reviews.mkdir(parents=True,exist_ok=True)
    while not (EXTRA/'ACCEPTANCE_V1.json').exists():
        items=[('labels',f'b16_s218_labels_p00_v2',EXTRA/'labels_v2/part00')]
        items += [(mode,f'b16_s218_{mode.lower()}_formal_v1',EXTRA/f'workflow/scorers/{mode}_S20261027/formal') for mode in ['AUX8','JOINT8']]
        for name,task,folder in items:
            out=reviews/(name+'_EARLY_CONTENT_V1.json');start=POOL/'claims'/task/'STARTED.json'
            if out.exists() or not start.exists():continue
            elapsed=time.time()-datetime.datetime.fromisoformat(read(start)['time']).timestamp()
            if elapsed<300:continue
            if name=='labels':
                committed=list(folder.glob('block*/COMPLETE.json'))[:2]
                if not committed:
                    assert elapsed<900,'No S218 label checkpoint after fifteen minutes';continue
                checks=[]
                for p in committed:
                    d=read(p);assert ref(d['arrays']['path'])==d['arrays'];z=np.load(d['arrays']['path'])
                    assert z['labels'].shape==(len(z['indices']),33,5,2)
                    assert np.isfinite(z['labels'][z['valid']]).all()
                    assert np.isin(z['labels'][...,0][z['valid'][...,0]],[0.,1.]).all()
                    assert (z['labels'][z['valid']]>=0).all() and (z['labels'][z['valid']]<=1).all()
                    checks.append(ref(p))
            else:
                if not (folder/'INITIALIZATION.json').exists() or not (folder/'LIVE.json').exists():
                    assert elapsed<900,('S218 formal has no initialization/live after fifteen minutes',name);continue
                init=read(folder/'INITIALIZATION.json');live=read(folder/'LIVE.json')
                assert init['no_A3_training'] and init['real_only'] and not init['engineering_only']
                assert init['new_head_initialization_did_not_advance_original_RNG'] and init['extra_loss_coefficient']==1/3
                assert all(np.isfinite(live[k]) for k in ['loss','old_component','new_component','ranking','gradient'])
                checks=[ref(folder/'INITIALIZATION.json')]
            save(out,dict(status='PASS_S218_EARLY_ACTUAL_CONTENT',name=name,elapsed_seconds=elapsed,
                time=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,not_full_acceptance=True))
            print('S218_SCIENTIFIC_FIVE_MINUTE_CONTENT_PASS',name,round(elapsed,1),flush=True)
        time.sleep(60)
    print('S218_FOUR_ROW_INDEPENDENT_ACCEPTANCE_READY',flush=True)
