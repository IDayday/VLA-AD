"""Hosted source, five-minute content and complete-label readiness events."""
from s215_common_v1 import *
import numpy as np
POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    out=ROOT/'resources/synthetic_reviews';out.mkdir(parents=True,exist_ok=True)
    while True:
        finished=0
        for domain,name,short in [('enterprise','S216_targeted_build','s216'),('SimScale','S217_score_aux','s217')]:
            source=ROOT/name/'ELIGIBILITY_V2.json';source_event=out/(short+'_ELIGIBILITY_EVENT_V1.json')
            if source.exists() and not source_event.exists():
                d=read(source);save(source_event,dict(status='SOURCE_ELIGIBILITY_READY',pool=d['pool'],eligible=d['eligible'],
                    excluded=d['excluded'],exclusions=d['exclusion_reasons'],source=ref(source)))
                print('SYNTHETIC_SOURCE_READY',domain,d['pool'],d['eligible'],d['exclusion_reasons'],flush=True)
            start_times=[]
            for part in range(4):
                p=POOL/'claims'/f'b16_{short}_generation_p{part:02d}_v1/STARTED.json'
                if p.exists():start_times.append(datetime.datetime.fromisoformat(read(p)['time']).timestamp())
            review=out/(short+'_EARLY_FORMAL_GENERATION_V1.json')
            if start_times and not review.exists():
                elapsed=time.time()-min(start_times)
                if elapsed>=300:
                    paths=list((ROOT/'synthetic_generation_v1/formal'/domain/'cases').glob('*/COMPLETE.json'))[:3]
                    if len(paths)<3:
                        assert elapsed<900,('Insufficient synthetic formal commits after fifteen minutes',domain)
                    else:
                        checks=[]
                        for path in paths:
                            d=read(path);assert not d['engineering_only'] and d['no_old_RL_hidden_or_labels']
                            assert d['source_row']['eligible'] and d['source_row']['legal_TRAIN_ancestry']
                            assert d['source_row']['frame_type']=='SYNTHETIC';z=np.load(d['arrays']['path'])
                            assert z['G5_actual'].shape==((33 if domain=='SimScale' else 1),5,8,3)
                            assert np.isfinite(z['G5_actual']).all() and z['mask'].any()
                            assert z['aux'].shape==(24,)
                            if domain=='SimScale':assert z['A3_prediction_S0'].shape==(33,8,3)
                            checks.append(ref(path))
                        save(review,dict(status='PASS_EARLY_CURRENT_IL_SYNTHETIC_FORMAL_CONTENT',elapsed=elapsed,
                            domain=domain,checks=checks,not_full_population_acceptance=True))
                        print('SYNTHETIC_FIVE_MINUTE_FORMAL_CONTENT_PASS',domain,round(elapsed,1),flush=True)
            ready=ROOT/'synthetic_feedback_v1'/domain/'COMPLETE.json';event=out/(short+'_FULL_LABEL_EVENT_V1.json')
            if ready.exists():
                finished+=1
                if not event.exists():
                    d=read(ready);save(event,dict(status='SYNTHETIC_FULL_CANDIDATE_LABELS_READY',source=ref(ready),
                        domain=domain,scenes=d['scenes'],Base_S0_groups=d['Base_S0_groups']))
                    print('SYNTHETIC_FULL_LABELS_READY_FOR_NEXT_STAGE',domain,d['scenes'],d['Base_S0_groups'],flush=True)
        if finished==2:break
        time.sleep(60)
