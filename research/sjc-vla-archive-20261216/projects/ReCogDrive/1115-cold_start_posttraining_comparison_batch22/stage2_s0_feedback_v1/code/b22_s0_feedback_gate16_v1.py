"""Actual16 S0 feedback, 128 TRAIN teacher scenes, compare old S0 only for engineering."""
from b21_common_v1 import *
import subprocess


def main():
    import numpy as np
    old=W/'1113-minimal_repair_workflow_cost_batch21';library=old/'G1_FULL_REFERENCE/library/v1/COMPLETE.json'
    physical=ROOT/'configs/PHYSICAL_S0_FORMAL_V1.json'
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_s0_feedback_pool_v1.py'),
        '--library',str(library),'--physical',str(physical),'--scope','real16','--processes','4'],check=True)
    cases=read(read(physical)['cases']['path']);maximum={};compared=0
    for i in cases['teacher32'][:128]:
        token=cases['cases'][i]['token'];new=ROOT/'REPAIR_S0/feedback/v1/K32/real16/cases'/token/'COMPLETE.json'
        prior=old/'G1_FULL_REFERENCE/feedback/v1/K32/formal/cases'/token/'COMPLETE.json'
        p=read(new);d=read(prior);a=np.load(p['arrays']['path']);b=np.load(d['arrays']['path'])
        for key in a.files:
            reference=b[key] if key in ['delta','teacher_final'] else b[key][:,:,0:1]
            assert reference.shape==a[key].shape
            e=float(abs(a[key]-reference).max());maximum[key]=max(maximum.get(key,0.),e)
            assert e<(2e-4 if key=='trajectories' else 1e-6 if key=='teacher_final' else 1e-8),(i,key,e)
        compared+=1
    save(ROOT/'engineering/FEEDBACK_ACTUAL16_S0_V1.json',dict(status='PASS_B22_S0_ACTUAL16_OFFICIAL_CONDITIONAL_FEEDBACK',
        time=stamp(),actual_devices=16,processes_per_GPU=4,scenes=compared,candidates=33,noises=1,
        numerical_comparison_to_old_S0_limited_to_engineering=True,maximum_errors=maximum,
        new_Base_context=ref(ROOT/'shared_prefix/Base_S0/formal/COMPLETE.json'),
        formal_feedback_still_must_be_newly_generated=True))
    print('B22_S0_FEEDBACK_ACTUAL16_GATE_PASS',maximum,flush=True)


if __name__=='__main__':main()
