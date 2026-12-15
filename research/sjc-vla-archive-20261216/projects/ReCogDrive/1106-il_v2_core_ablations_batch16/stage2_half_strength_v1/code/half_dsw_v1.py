"""Actual single-card source/trajectory/scoring gate for the new half bank."""
from half_common_v1 import *
import fcntl,subprocess,socket

if __name__=='__main__':
    assert socket.gethostname().startswith('dsw-')
    preparation=read(ROOT/'resources/PREPARATION_V1.json');library=Path(preparation['library']['path'])
    lock=S/'runtime/DSW_SINGLE_GPU.lock'
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        log=ROOT/'logs/DSW_feedback_v1.log';log.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',B16_LIBRARY_PATH=str(library),PYTHONDONTWRITEBYTECODE='1',
                 PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]))
        with log.open('x') as output:
            subprocess.run([sys.executable,'-u','-B',str(B16/'frozen/feedback_v1/b16_feedback_worker.py'),
                            '--scope','DSW','--rank','0','--world','1'],env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
        lib=read(library);folder=B16/'feedback'/lib['branch']/lib['variant']/'K32'
        gate=read(folder/'DSW_GATE.json');assert gate['status']=='PASS_B13_IL_FULL_FEEDBACK_DSW' and gate['five_noises']
        import numpy as np
        cases=list((folder/'DSW/cases').glob('*/COMPLETE.json'));assert len(cases)==1
        case=read(cases[0]);z=np.load(case['arrays']['path']);unit=np.load(lib['artifact']['path'])['delta']
        assert np.array_equal(z['delta'][0],unit) and z['trajectories'].shape==(1,33,5,8,3)
        assert np.isfinite(z['trajectories']).all() and np.isfinite(z['components']).all()
        assert len(gate['exact_per_call_KV_parity'])==2
        save(ROOT/'acceptance/DSW_FEEDBACK_V1.json',dict(status='PASS_S225_HALF_STRENGTH_DSW_ACTUAL_FEEDBACK',
            library=ref(library),source_preparation=ref(ROOT/'resources/PREPARATION_V1.json'),
            original_DSW_gate=ref(folder/'DSW_GATE.json'),case=ref(cases[0]),candidate_count=33,noises=5,
            scalar_KV_parity_checked=True,exact_half_delta=True,not_a_formal_result=True))
        print('S225_DSW_ACTUAL_HALF_STRENGTH_GATE_PASS',flush=True)
