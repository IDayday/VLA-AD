"""Serial DSW native-G, all-33, all-five-noise, true metric feedback gates."""
from s215_common_v1 import ROOT,B16,read,ref,save
import fcntl,json,os,subprocess,sys
import numpy as np

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);rows=[]
        for path in read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries']:
            lib=read(path);assert lib['D0'] is None and lib['native_alpha'] is None and lib['native_cap_D0'] is None
            folder=B16/'feedback'/lib['branch']/lib['variant'];gate=folder/'K32/DSW_GATE.json'
            if not gate.exists():
                log=ROOT/'logs'/f"S213_C{lib['construction_seed']}_DSW.log";log.parent.mkdir(parents=True,exist_ok=True)
                env=dict(os.environ,B16_LIBRARY_PATH=path,PYTHONDONTWRITEBYTECODE='1',
                    PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]))
                with log.open('x') as f:
                    subprocess.run([sys.executable,'-u','-B',str(B16/'frozen/feedback_v1/b16_feedback_worker.py'),
                        '--scope','DSW','--rank','0','--world','1'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            d=read(gate);assert d['five_noises'] and len(d['exact_per_call_KV_parity'])==2
            cases=list((folder/'K32/DSW/cases').glob('*/COMPLETE.json'));assert len(cases)==1
            z=np.load(read(cases[0])['arrays']['path']);bank=np.load(lib['artifact']['path'])['delta']
            assert z['trajectories'].shape==(1,33,5,8,3) and np.array_equal(z['delta'][0],bank)
            assert all(np.isfinite(z[k]).all() for k in ['trajectories','states','terms','components'])
            assert z['states'].dtype==np.float64 and not bank[0].any()
            rows.append(dict(library=ref(path),DSW_gate=ref(gate),all33_five_noises=True,
                no_main_amplitude_or_cap=True,actual_frozen_G=True))
            print('S213_NATIVE_G_DSW_PASS',lib['construction_seed'],flush=True)
        save(ROOT/'resources/S213_DSW_ACCEPTANCE_V1.json',dict(status='PASS_S213_THREE_LIBRARIES_NATIVE_G_DSW',
            rows=rows,single_card_serial=True,not_a_formal_multicard_acceptance=True))

if __name__=='__main__':main()
