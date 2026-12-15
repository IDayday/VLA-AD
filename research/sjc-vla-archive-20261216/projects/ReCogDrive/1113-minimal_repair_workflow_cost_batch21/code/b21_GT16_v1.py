"""Actual 16 distinct-device pairing gate; exact frozen protocol and full S0 scoring."""
from b21_common_v1 import *
import subprocess,argparse

def main():
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');assert len(devices)==16 and len(set(devices))==16
    out=ROOT/'engineering/GT_real16_pool_v1';out.mkdir(parents=True,exist_ok=False)
    children=[];start=time.perf_counter()
    for rank,device in enumerate(devices):
        log=(out/f'rank{rank:03d}.log').open('x')
        p=subprocess.Popen([sys.executable,'-u','-B',str(ROOT/'code/b21_pair_worker_v1.py'),'--scope','real16','--rank',str(rank),'--world','16'],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
        children.append((p,log,rank))
    errors=[]
    for p,log,rank in children:
        rc=p.wait();log.close()
        if rc:errors.append(dict(rank=rank,exit_code=rc))
    assert not errors,errors
    import numpy as np
    cases=read(B13/'stage4_v2/pairs/CASES.json')['cases'][:16];rows=[]
    for case in cases:
        base=ROOT/'engineering/GT/real16/cases'/case['token'];old=B13/'stage4_v2/pairs/cases'/case['token']
        current=read(base/'COMPLETE.json');original=read(old/'COMPLETE.json')
        assert current['best_cap']==original['best_cap'] and current['high_quality_S0']==original['high_quality_S0']
        for cap in [.005,.02,.1]:
            now=read(base/f'cap{cap:g}/COMPLETE.json');previous=read(old/f'cap{cap:g}/COMPLETE.json')
            a=np.load(now['artifact']['path']);b=np.load(previous['artifact']['path'])
            assert np.array_equal(a['parameters'],b['parameters']) and np.array_equal(a['trajectories'],b['trajectories']),(case['token'],cap)
            assert now['selected_index']==previous['selected_index'] and now['selected']==previous['selected'],(case['token'],cap)
        rows.append(dict(index=case['global_index'],token=case['token'],all_three_caps_parameters_and_trajectories_bit_exact=True,
            full_official_S0_checkpoint_scores_exact=True,high_quality=current['high_quality_S0']))
    save(ROOT/'engineering/GT_REAL16_V1.json',dict(status='PASS_B21_TRUE16_MINIMAL_GT_PAIRING_AND_OFFICIAL_SELECTION',time=stamp(),
        seconds=time.perf_counter()-start,devices=devices,world=16,rows=rows,
        exactly_one_GT_optimization_process_per_device=True,unused_GT_reference_and_transfer_omitted=True))
    print('B21_GT_TRUE16_GATE_PASS',len(rows),flush=True)

if __name__=='__main__':main()
