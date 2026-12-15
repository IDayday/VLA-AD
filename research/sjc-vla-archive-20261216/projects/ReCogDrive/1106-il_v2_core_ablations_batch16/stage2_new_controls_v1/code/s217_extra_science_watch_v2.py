"""Read-only early scientific checks for both matched extra-exposure F runs."""
from s215_common_v1 import *
import math

if __name__ == '__main__':
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    accepted = ROOT/'S217_score_aux/ACCEPTANCE_V1.json'
    reviewed = set()
    while not accepted.exists():
        for name in ['REAL_EXTRA', 'SYN_EXTRA']:
            gate_result=pool/'results'/f'b16_s217_{name.lower()}_F_real16_v1.json'
            if gate_result.exists():
                assert read(gate_result)['status']=='COMPLETE',(name,'Original F actual16 gate failed; inspect before any formal training')
            mapping=ROOT/'resources/S217_FORMAL_TASKS_ACTIVE_V2.json'
            if not mapping.exists():continue
            task=read(mapping)['tasks'][name]
            started = pool/'claims'/task/'STARTED.json'
            result = ROOT/'S217_score_aux/scientific_reviews'/f'{name}_EARLY_V1.json'
            if name in reviewed or result.exists() or not started.exists():
                continue
            elapsed = time.time()-datetime.datetime.fromisoformat(read(started)['time']).timestamp()
            if elapsed < 300:
                continue
            cfg = read(ROOT/'S217_score_aux/configs'/f'{name}_v2.json')
            run = Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal'
            if not (run/'LIVE.json').exists():
                assert elapsed < 900, (task, 'No scientific live output', elapsed)
                continue
            initial, live = read(run/'INITIALIZATION.json'), read(run/'LIVE.json')
            assert all(math.isfinite(live[k]) for k in ['loss','component','ranking','gradient','extra_component'])
            assert initial['no_A3_training'] and initial['extra_kind'] == name
            assert initial['behavior_prediction'] == ref(cfg['fixed_main_prediction'])
            assert read(cfg['extra_inputs_proof'])['frozen_main_A3'] == read(B16/'resources/NEW_BASELINE.json')['auxiliary']
            assert initial['beta'] == .25 and initial['main_updates_unchanged'] == 5364
            save(result, dict(status='PASS_S217_EARLY_MATCHED_EXTRA_F_CONTENT', time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                task=task, elapsed_seconds=elapsed, within_target_window=elapsed <= 600,
                live=live, initialization=ref(run/'INITIALIZATION.json'), full_acceptance_pending=True))
            print('S217_EXTRA_F_EARLY_SCIENTIFIC_CONTENT', name, elapsed, flush=True)
            reviewed.add(name)
        time.sleep(60)
    print('S217_EXTRA_F_FULL_ACCEPTANCE_READY', ref(accepted), flush=True)
