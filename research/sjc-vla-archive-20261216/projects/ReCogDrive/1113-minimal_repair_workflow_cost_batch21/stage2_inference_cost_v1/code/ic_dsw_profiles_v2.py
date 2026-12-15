"""Wait for raw parity, collect separate short probes on the DSW card."""
from ic_common_v2 import *
import fcntl,subprocess

def main():
    while not (ROOT/'acceptance/THREE_DSW_RAW_GATES_V1.json').exists():time.sleep(30)
    lock=(SUP/'runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    for route in ROUTES:
        p=ROOT/'profiles_v2/DSW'/route/'rank00/COMPLETE.json'
        if p.exists():continue
        out=ROOT/'logs/DSW_profiles_v2';out.mkdir(parents=True,exist_ok=True)
        with (out/(route+'.log')).open('x') as log:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/ic_profile_v2.py'),'worker',
                '--scope','DSW','--route',route],stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1'),check=True)
        print('B21_S2_DSW_PROFILE_COLLECTED',route,flush=True)
    save(ROOT/'engineering/THREE_DSW_PROFILE_COUNTS_V2.json',dict(status='COLLECTED_B21_S2_DSW_PROFILES_REQUIRE_COVERAGE_REVIEW',
        time=stamp(),sources=[ref(ROOT/'profiles_v2/DSW'/r/'rank00/COMPLETE.json') for r in ROUTES]))

if __name__=='__main__':main()
