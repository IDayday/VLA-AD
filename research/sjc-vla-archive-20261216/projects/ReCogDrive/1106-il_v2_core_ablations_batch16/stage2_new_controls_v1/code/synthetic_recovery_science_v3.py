"""Check fresh post-recovery cases, rather than re-counting preserved old cases."""
from s215_common_v1 import *
import numpy as np
POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    checked=set()
    while len(checked)<2:
        for short,domain in [('s216','enterprise'),('s217','SimScale')]:
            if short in checked:continue
            root=ROOT/'synthetic_generation_v1/formal'/domain
            full=(root/'COMPLETE.json').exists()
            starts=[POOL/'claims'/f'b16_{short}_generation_p{i:02d}_v3/STARTED.json' for i in range(4)]
            times=[datetime.datetime.fromisoformat(read(p)['time']).timestamp() for p in starts if p.exists()]
            if not times:
                if full:checked.add(short)
                continue
            elapsed=time.time()-min(times)
            if not full and elapsed<300:continue
            paths=[p for p in (root/'cases').glob('*/COMPLETE.json') if p.stat().st_mtime>=min(times)][:3]
            if len(paths)<3 and not full:
                assert elapsed<900,(domain,'No fresh corrected-driver commits after15minutes',elapsed)
                continue
            # A fully reused completed bank is accepted only through its merge;
            # fresh-case counts are reported honestly as zero when appropriate.
            for path in paths:
                d=read(path);assert not d['engineering_only'] and d['no_old_RL_hidden_or_labels']
                assert d['source_row']['eligible'] and d['source_row']['legal_TRAIN_ancestry']
                assert d['source_row']['frame_type']=='SYNTHETIC' and d['IL_head_identity']['all_action_head_tensors_exact']
                z=np.load(d['arrays']['path']);assert z['z'].shape==(2800,384) and z['aux'].shape==(24,)
                assert z['G5_actual'].shape==((33 if domain=='SimScale' else 1),5,8,3)
                assert np.isfinite(z['G5_actual']).all()
                if domain=='SimScale':assert np.isfinite(z['A3_prediction_S0']).all()
            save(ROOT/'resources/synthetic_reviews'/f'{short}_PROGRESS_V3_FRESH_CONTENT.json',dict(
                status='PASS_CORRECTED_DRIVER_FRESH_SCIENTIFIC_CONTENT',domain=domain,elapsed_seconds=elapsed,
                fresh_case_checks=[ref(p) for p in paths],within_target_window=elapsed<=600,
                generation_already_complete=full,preserved_cases_not_counted_as_fresh=True,
                full_labels_and_final_ordinary_models_still_required=True))
            print('SYNTHETIC_CORRECTED_DRIVER_CONTENT_PASS',domain,elapsed,len(paths),full,flush=True);checked.add(short)
        if len(checked)<2:time.sleep(60)
