"""Early semantic validation of raw-input benchmarks; timings accepted separately."""
from s215_common_v1 import *
import numpy as np
POOL=Path('/mnt/workspace/compute-pool/pools/main')
if __name__=='__main__':
    definitions=[('S213_FIRST_RANDOM_LATENT','random_raw_cost_v1','b16_s213_first_random_latent_raw_formal_v1'),
        ('S214_FIRST_RANDOM_NATIVE','random_raw_cost_v2','b16_s214_first_random_native_raw_formal_v2')]
    finished=set()
    while len(finished)<2:
        for name,parent,task in definitions:
            if name in finished:continue
            root=ROOT/parent/name
            if (root/'ACCEPTANCE.json').exists():
                print('RANDOM_RAW_FULL_BENCHMARK_ACCEPTED',name,flush=True);finished.add(name);continue
            start=POOL/'claims'/task/'STARTED.json';review=root/'EARLY_VALIDATION_CONTENT_V1.json'
            if not start.exists() or review.exists():continue
            elapsed=time.time()-datetime.datetime.fromisoformat(read(start)['time']).timestamp()
            if elapsed<300:continue
            paths=list(root.glob('card*/formal/*/VALIDATION_TRAJECTORIES.npz'))[:3]
            if not paths:
                assert elapsed<900,(task,'No finished validation material after15minutes',elapsed)
                continue
            rows=[]
            for path in paths:
                z=np.load(path);assert len(z['indices'])==128 and len(z['choices'])==128
                assert z['trajectories'].shape==z['reference'].shape==(128,5,8,3)
                error=float(abs(z['trajectories']-z['reference']).max());assert error<2e-4
                rows.append(dict(source=ref(path),maximum_trajectory_error=error,full128_five_noise_validation=True))
            save(review,dict(status='PASS_EARLY_RAW_BENCHMARK_VALIDATION_CONTENT',task=task,elapsed_seconds=elapsed,
                within_target_window=elapsed<=600,checks=rows,not_final_timing_acceptance=True))
            print('RANDOM_RAW_FIVE_MINUTE_VALIDATION_CONTENT_PASS',name,elapsed,flush=True)
        if len(finished)<2:time.sleep(60)
