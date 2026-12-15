"""Single-card functional smoke for the paired raw-image timing worker."""
from pathlib import Path
import importlib.util
import socket
import sys
from s201_actual_matching_v1 import read, ref, save
from actual_runtime_DSW_v1 import setup, entry

ROOT=Path(__file__).resolve().parents[1]

def main():
    setup()
    import torch
    import b13_common
    from actual_candidate_runtime_v1 import Runtime as Actual, payload
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    b13_common.TASKROOT=ROOT;b13_common.environment('Base_budget_dual_DSW_v2')
    X=ROOT.parent.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
    sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit',str(X/'code')]
    spec=importlib.util.spec_from_file_location('B16S2_budget_main_runtime_DSW',X/'code/runtime_perf.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline=read(ROOT.parent/'resources/NEW_BASELINE.json')
    main_entry=dict(label='FrozenMainBudgetTimingReference',Base_only=False,config=baseline['config'],
                    auxiliary=baseline['auxiliary'],scorer=baseline['scorer'])
    main_model=module.Runtime(main_entry)
    actual=Actual(entry(),base_sampling=True,count=33,per_execution=True)
    protocol=read(X/'deployment_final_v2/PROTOCOL.json')
    case=protocol['cases'][0]
    try:
        reference=main_model.run(payload(case),variant='affine',output_noise=0)
        assert reference['candidates']==33
        checks=[]
        for count in [2,4,8,16,33]:
            actual.set_count(count)
            result=actual.run(payload(case),variant='fast_cached',output_noise=0)
            assert result['candidates']==count and result['zero_intervention'] and result['no_A_loaded']
            checks.append(dict(N=count,choice=result['choice']))
        save(ROOT/'resources/BASE_BUDGET_DUAL_DSW_V2.json',dict(
            status='PASS_RAW_BUDGET_DUAL_RUNTIME_DSW',checks=checks,
            same_reference=ref(ROOT.parent/'resources/NEW_BASELINE.json'),
            no_latency_conclusion_from_DSW=True,no_N_choice_from_DSW=True,
            raw_inputs=True,prototype_F_not_Base_quality=True))
        print('BASE_BUDGET_DUAL_RUNTIME_DSW_PASS',flush=True)
    finally:
        main_model.pool.shutdown(wait=True);actual.pool.shutdown(wait=True)

if __name__=='__main__':main()
