"""Serial DSW-only actual original-G/five-noise smoke for each random bank."""
from pathlib import Path
import os,sys,json,subprocess,datetime,fcntl,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
def read(p):return json.loads(Path(p).read_text())
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    p=B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock';p.parent.mkdir(parents=True,exist_ok=True)
    lock=p.open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[]
    for path in read(ROOT/'resources/LIBRARIES_V1.json')['libraries']:
        lib=read(path);assert lib['kind']=='S255_LEARNED_D48_RANDOM_DIRECTIONS' and lib['K']==32 and lib['dimension']==48
        assert hashlib.sha256(Path(lib['artifact']['path']).read_bytes()).hexdigest()==lib['artifact']['sha256']
        folder=B16/'feedback'/lib['branch']/lib['variant'];gate=folder/'K32/DSW_GATE.json'
        if not gate.exists():
            log=ROOT/'logs'/('DSW_FEEDBACK_'+str(lib['construction_seed'])+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,B16_LIBRARY_PATH=path,PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=os.pathsep.join([str(B16/'frozen/feedback_v1'),str(B16/'frozen/train_v1')]))
            with log.open('x') as f:subprocess.run([sys.executable,'-u','-B',str(B16/'frozen/feedback_v1/b16_feedback_worker.py'),
                '--scope','DSW','--rank','0','--world','1'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        g=read(gate);assert g['status']=='PASS_B13_IL_FULL_FEEDBACK_DSW' and g['five_noises'] and len(g['exact_per_call_KV_parity'])==2
        cases=list((folder/'K32/DSW/cases').glob('*/COMPLETE.json'));assert len(cases)==1
        z=np.load(read(cases[0])['arrays']['path']);bank=np.load(lib['artifact']['path'])
        assert z['trajectories'].shape==(1,33,5,8,3) and np.array_equal(z['delta'][0],bank['delta'])
        assert np.isfinite(z['components']).all() and np.isfinite(z['terms']).all()
        rows.append(dict(library=path,construction_seed=lib['construction_seed'],gate=str(gate),
            actual_original_IL_G=True,five_noises=True,all_33_candidates=True,finite_feedback=True))
        print('B16_S255_RANDOM_D48_DSW_PASS',lib['construction_seed'],flush=True)
    p=ROOT/'resources/DSW_FEEDBACK_ACCEPTANCE_V1.json'
    with p.open('x') as f:json.dump(dict(status='PASS_THREE_S255_RANDOM_D48ERENCE_ACTUAL_G_DSW',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows),f,indent=2);f.write('\n')
if __name__=='__main__':main()
