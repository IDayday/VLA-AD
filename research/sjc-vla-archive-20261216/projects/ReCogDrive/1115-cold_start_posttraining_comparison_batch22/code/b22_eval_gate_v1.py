from b22_common_v1 import *
import argparse,subprocess

def run():
    proof=read(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json')
    subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/b22_evaluate_v1.py'),'pool','--group','B22-SFT-NAT','--name','EVAL_REAL16_E0',
        '--spec',str(ROOT/'configs/EVAL_ENGINEERING_E0_V1.json'),'--cache-scope','real16','--processes',str(proof['selected_processes'])],check=True)

def accept():
    import numpy as np
    p=ROOT/'evaluation/B22-SFT-NAT/EVAL_REAL16_E0/COMPLETE.json';d=read(p);assert d['actual_devices']==16
    gold=np.load(read(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json')['golden']['path']);actual=np.load(d['artifact']['path'])
    assert np.array_equal(gold['indices'],actual['indices']);maximum=float(np.max(np.abs(gold['trajectories']-actual['trajectories'])))
    assert maximum<2e-4,maximum
    save(ROOT/'acceptance/EVAL_REAL16_V1.json',dict(status='PASS_B22_NATIVE_EVAL_ACTUAL16_PARITY',time=stamp(),actual_devices=16,
        scenes=128,noises=5,max_trajectory_error=maximum,source=ref(p),golden=read(ROOT/'acceptance/EVAL_CONCURRENCY_DSW_V1.json')['golden']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','accept']);a=p.parse_args();run() if a.action=='run' else accept()
