"""Hosted wait for final new-control delivery evidence, with conditional-zero branches."""
from s215_common_v1 import *
import subprocess
if __name__=='__main__':
    target=ROOT/'resources/REPORT_SCOPE_ACCEPTANCE_V1.json'
    while not target.exists():
        paths=[ROOT/'S215_native_DrivoR_Nav2/ACCEPTANCE.json',ROOT/'S215_native_DrivoR_Nav2/performance/ACCEPTANCE.json',
            ROOT/'S217_score_aux/ACCEPTANCE_V1.json',ROOT/'S218_v2_component_alignment/ACCEPTANCE_V1.json']
        for row in read(ROOT/'resources/S213_TASK_GRAPH_V1.json')['models']:
            cfg=read(row['config']['path'])
            paths += [B16/'accepted'/(cfg['name']+'.json'),ROOT/'S214_native_random'/f'C{row["construction_seed"]}/ACCEPTANCE.json']
        paths += [ROOT/'random_raw_cost_v1'/name/'ACCEPTANCE.json' for name in ['S213_FIRST_RANDOM_LATENT','S214_FIRST_RANDOM_NATIVE']]
        paths += [ROOT/'S218_v2_component_alignment/REPEATS'/f'S{seed}/ACCEPTANCE_V1.json' for seed in [20261026,20261028]]
        enterprise=[ROOT/'S216_targeted_build/ACCEPTANCE_V1.json',
            ROOT/'S216_targeted_build/pairing_v1/NO_ELIGIBLE_FAILURES_V1.json',
            ROOT/'S216_targeted_build/library_fit_v1/NO_NEW_QUALIFIED_PAIR_V1.json']
        if all(p.exists() for p in paths) and any(p.exists() for p in enterprise):
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/accept_report_scope_v1.py')],check=True)
            break
        time.sleep(60)
    print('B16_ALL_NEW_CONTROL_SCOPE_GATE_READY_FOR_COMBINED_REPORT',ref(target),flush=True)
