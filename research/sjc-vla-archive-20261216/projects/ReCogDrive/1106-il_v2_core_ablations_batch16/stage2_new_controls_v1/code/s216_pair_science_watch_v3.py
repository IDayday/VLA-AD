"""Hosted early content and independent pairing acceptance events."""
from s215_common_v1 import *
import math
PAIR=ROOT/'S216_targeted_build/pairing_v1'
POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    review=PAIR/'EARLY_SCIENTIFIC_CONTENT_V3.json'
    while not (PAIR/'FULL_ACCEPTANCE_V1.json').exists():
        if (PAIR/'NO_ELIGIBLE_FAILURES_V1.json').exists():
            print('S216_NO_ELIGIBLE_FAILURES_ACCEPTED',flush=True);exit(0)
        starts=[POOL/'claims'/f'b16_s216_pairs_p{i:02d}_v2/STARTED.json' for i in range(4)]
        times=[datetime.datetime.fromisoformat(read(p)['time']).timestamp() for p in starts if p.exists()]
        if times and not review.exists():
            elapsed=time.time()-min(times)
            if elapsed>=300:
                paths=list((PAIR/'formal/cases').glob('*/initial/COMPLETE.json'))[:3]
                assert paths or elapsed<900,('No initial synthetic pair outputs',elapsed)
                if paths:
                    for path in paths:
                        d=read(path);assert not d['engineering_only'] and d['frame_type']=='SYNTHETIC'
                        assert d['case']['baseline_ePDMS_per_noise'][0]<70 and d['native_error']<2e-4
                        assert len(d['transfer_scores'])==5
                        for c in d['caps']:
                            cap=read(c['path']);assert cap['steps']==24 and len(cap['gradients'])==24
                            assert all(math.isfinite(v) for v in cap['gradients']) and cap['relative_edit']<=cap['cap']+1e-7
                    save(review,dict(status='PASS_S216_EARLY_TRUE_PAIRING_CONTENT',elapsed_seconds=elapsed,
                        within_target_window=elapsed<=600,checks=[ref(p) for p in paths],not_full_acceptance=True))
                    print('S216_PAIR_EARLY_SCIENTIFIC_CONTENT_PASS',elapsed,flush=True)
        time.sleep(60)
    d=read(PAIR/'FULL_ACCEPTANCE_V1.json');print('S216_ALL_PAIRS_ACCEPTED',d['cases'],d['qualified'],flush=True)
