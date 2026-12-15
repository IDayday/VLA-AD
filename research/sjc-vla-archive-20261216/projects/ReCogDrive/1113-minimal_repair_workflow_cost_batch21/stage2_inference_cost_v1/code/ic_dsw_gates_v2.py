"""Serialize current three-route raw-image smoke checks on the DSW card."""
from ic_common_v2 import *
import fcntl,subprocess

def main():
    lock=(SUP/'runtime/DSW_SINGLE_GPU.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX)
    for route in ROUTES:
        p=ROOT/'timing_v2/DSW/card00'/route/'COMPLETE.json'
        if p.exists():
            assert read(p)['status']=='PASS_B21_S2_RAW_ROUTE_FUNCTIONAL_GATE';continue
        folder=ROOT/'logs/DSW_v2';folder.mkdir(parents=True,exist_ok=True)
        with (folder/(route+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/ic_benchmark_v2.py'),'worker',
                '--scope','DSW','--route',route],stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'),check=True)
        print('B21_S2_DSW_ROUTE_READY',route,flush=True)
    save(ROOT/'acceptance/THREE_DSW_RAW_GATES_V1.json',dict(status='PASS_B21_S2_ALL_THREE_DSW_RAW_GATES',time=stamp(),
        routes=[ref(ROOT/'timing_v2/DSW/card00'/r/'COMPLETE.json') for r in ROUTES],
        no_DLC_single_card_task=True))

if __name__=='__main__':main()
