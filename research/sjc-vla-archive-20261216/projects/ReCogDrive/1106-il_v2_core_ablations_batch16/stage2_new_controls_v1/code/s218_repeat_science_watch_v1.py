"""Hosted checks for predeclared F-only seed repeats, no manual polling."""
from s215_common_v1 import *
import numpy as np
EXTRA=ROOT/'S218_v2_component_alignment';POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    reported=set()
    while len(reported)<2:
        for seed in [20261026,20261028]:
            accepted=EXTRA/f'REPEATS/S{seed}/ACCEPTANCE_V1.json'
            if accepted.exists():
                if seed not in reported:
                    d=read(accepted);assert d['F_training_seed']==seed
                    print('S218_F_ONLY_REPEAT_SCIENTIFIC_ACCEPTED',seed,[(r['row'],r['metrics'][-1]['ePDMS']) for r in d['rows']],flush=True);reported.add(seed)
                continue
            for mode in ['AUX8','JOINT8']:
                path=EXTRA/f'scientific_reviews/{mode}_S{seed}_EARLY_CONTENT_V1.json'
                task=f'b16_s218_{mode.lower()}_S{seed}_formal_v1';start=POOL/'claims'/task/'STARTED.json'
                if path.exists() or not start.exists():continue
                elapsed=time.time()-datetime.datetime.fromisoformat(read(start)['time']).timestamp()
                if elapsed<300:continue
                run=EXTRA/f'workflow/scorers/{mode}_S{seed}/formal'
                if not (run/'LIVE.json').exists():assert elapsed<900,(seed,mode,'No live');continue
                init=read(run/'INITIALIZATION.json');live=read(run/'LIVE.json')
                assert init['no_A3_training'] and init['seed']==seed and init['A3']==read(B16/'resources/NEW_BASELINE.json')['auxiliary']
                assert np.isfinite([live[k] for k in ['loss','old_component','new_component','ranking','gradient']]).all()
                save(path,dict(status='PASS_S218_EARLY_F_REPEAT_CONTENT',seed=seed,mode=mode,elapsed=elapsed,
                    init=ref(run/'INITIALIZATION.json'),fixed_A3_seed=20261027,not_full_acceptance=True))
                print('S218_F_REPEAT_FIVE_MINUTE_CONTENT_PASS',seed,mode,round(elapsed,1),flush=True)
        if len(reported)<2:time.sleep(60)
