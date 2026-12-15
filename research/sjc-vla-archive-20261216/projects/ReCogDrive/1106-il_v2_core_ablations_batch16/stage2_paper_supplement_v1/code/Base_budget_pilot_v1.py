"""Choose at most one extra N by raw latency, before Base F TEST evaluation."""
from pathlib import Path
import argparse
import importlib.util
import os
import socket
import subprocess
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path[:0]=[str(B16/'frozen/train_v1'),'/mnt/workspace/compute-pool']


def worker(args):
    from actual_runtime_DSW_v1 import setup,entry
    setup()
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment(f'Base_budget/card{args.rank}')
    X=B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
    sys.path[:0]=['/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit',str(X/'code'),str(ROOT/'code')]
    import torch
    from actual_candidate_runtime_v1 import Runtime as Actual,payload
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    spec=importlib.util.spec_from_file_location('B16S2_budget_main_runtime',X/'code/runtime_perf.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline=read(B16/'resources/NEW_BASELINE.json')
    main_entry=dict(label='FrozenMainBudgetTimingReference',Base_only=False,config=baseline['config'],
                    auxiliary=baseline['auxiliary'],scorer=baseline['scorer'])
    main=module.Runtime(main_entry);actual=Actual(entry(),base_sampling=True,count=33,per_execution=True)
    protocol_path=X/'deployment_final_v2/PROTOCOL.json';protocol=read(protocol_path)
    lookup={int(case['index']):case for case in protocol['cases']}
    warm=[lookup[int(i)] for i in protocol['warm_indices'][:8]]
    pilot=[lookup[int(i)] for i in protocol['pilot_indices']]
    assert len(pilot)==16 and len(warm)==8
    folder=ROOT/f'deployment/Base_budget_pilot_v1/card{args.rank:02d}';folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    try:
        for case in warm:main.run(payload(case),variant='affine',output_noise=0)
        reference=[]
        for repeat in range(2):
            for case in pilot:
                result=main.run(payload(case),variant='affine',output_noise=0)
                assert np.isfinite(result['end_to_end_ms']) and result['candidates']==33
                reference.append(result['end_to_end_ms'])
        for count in [2,4,8,16,33]:
            actual.set_count(count)
            for case in warm[:4]:actual.run(payload(case),variant='fast_cached',output_noise=0)
            values=[]
            for repeat in range(2):
                for case in pilot:
                    result=actual.run(payload(case),variant='fast_cached',output_noise=0)
                    assert result['candidates']==count and result['zero_intervention'] and result['no_A_loaded']
                    values.append(result['end_to_end_ms'])
            rows.append(dict(N=count,P50_ms=float(np.median(values)),P95_ms=float(np.quantile(values,.95)),requests=len(values)))
            # Only the parent reports shared task progress. Independent child
            # counters would race and make the public monotonic counter regress.
            print('BASE_BUDGET_MENU_POINT',args.rank,count,rows[-1],flush=True)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_B16_BASE_BUDGET_RAW_TIMING_PILOT',
            rank=args.rank,device=os.getenv('BUDGET_DEVICE'),hardware=torch.cuda.get_device_name(0),
            main_P50_ms=float(np.median(reference)),main_P95_ms=float(np.quantile(reference,.95)),N_rows=rows,
            raw_protocol=ref(protocol_path),raw_scene_indices=[int(case['index']) for case in pilot],
            warm_scene_indices=[int(case['index']) for case in warm],same_main_model=ref(B16/'resources/NEW_BASELINE.json'),
            prototype_F=entry()['scorer'],prototype_F_is_not_Base_matched_training=True,
            not_formal_deployment_cost_report=True,weights_not_selected_using_timing=True,
            no_Base_quality_or_Oracle_used_for_N_choice=True,
            every_request_raw_JPEG_decode_and_both_visual_paths_recomputed=True,
            two_models_resident_only_for_within_device_pilot_comparison=True))
    finally:main.pool.shutdown(wait=True);actual.pool.shutdown(wait=True)
    print('BASE_BUDGET_RAW_PILOT_RANK_COMPLETE',args.rank,flush=True)


def accept():
    folder=ROOT/'deployment/Base_budget_pilot_v1'
    rows=[read(folder/f'card{rank:02d}/COMPLETE.json') for rank in range(16)]
    assert len({row['device'] for row in rows})==16
    assert len({row['hardware'] for row in rows})==1
    primary=rows[0];target=primary['main_P50_ms']
    points=primary['N_rows'];assert [row['N'] for row in points]==[2,4,8,16,33]
    close=[row for row in points if abs(row['P50_ms']-target)/target<=.1]
    chosen=min(close or points,key=lambda row:(abs(row['P50_ms']-target),row['N']))
    out=ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json'
    save(out,dict(status='FROZEN_ONE_OPTIONAL_BASE_BUDGET_POINT_BY_RAW_TIMING',
        primary_device=0,main_P50_ms=target,selected_N=chosen['N'],N33_always_required=True,
        extra_F_model_required=chosen['N']!=33,maximum_extra_F_models=1,
        selected_P50_ms=chosen['P50_ms'],absolute_deviation_ms=abs(chosen['P50_ms']-target),
        relative_deviation=abs(chosen['P50_ms']-target)/target,
        decision_rule='Within 10 percent first if possible; closest primary-card raw P50, then smaller N. No quality-based tie-break.',
        primary_rows=points,replica_rows=rows,
        no_Base_F_TEST_evaluation_used=True,
        scope=ref(ROOT/'resources/EXECUTION_SCOPE_V2.json'),
        final_matched_F_cost_and_strict_choice_trajectory_metric_validation_still_required=True))
    print('BASE_N_POINT_FROZEN_BY_RAW_LATENCY',chosen['N'],target,chosen['P50_ms'],flush=True)


def launch(args):
    from poollib.monitor import progress
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=ROOT/'deployment/Base_budget_pilot_v1/launcher';folder.mkdir(parents=True,exist_ok=False)
    jobs=[]
    try:
        for rank,device in enumerate(devices):
            log=(folder/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',Path(__file__),'worker','--rank',str(rank)]
            jobs.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,BUDGET_DEVICE=device),
                                          stdout=log,stderr=subprocess.STDOUT),log,rank))
        while any(child.poll() is None for child,_,_ in jobs):
            failures=[(rank,child.returncode) for child,_,rank in jobs if child.poll() not in [None,0]]
            if failures:raise RuntimeError(failures)
            progress(sum((ROOT/f'deployment/Base_budget_pilot_v1/card{rank:02d}/COMPLETE.json').exists()
                         for _,_,rank in jobs),16,'Base_budget_raw_pilot_cards');time.sleep(15)
        assert all(child.returncode==0 for child,_,_ in jobs)
    finally:
        for child,_,_ in jobs:
            if child.poll() is None:child.terminate()
        for child,log,_ in jobs:
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            log.close()
    accept()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','accept'])
    p.add_argument('--rank',type=int,default=0);a=p.parse_args()
    worker(a) if a.action=='worker' else launch(a) if a.action=='launch' else accept()
