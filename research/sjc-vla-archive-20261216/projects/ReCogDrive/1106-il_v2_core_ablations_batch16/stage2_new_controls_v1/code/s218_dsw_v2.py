"""Sequential DSW-only true-input loss/gradient and stable-readout checks."""
from s215_common_v1 import *
import socket,subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
def main():
    assert read(EXTRA/'engineering/PILOT_LABELS_V1.json')['engineering_only']
    results=[]
    for mode in ['AUX8','JOINT8']:
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONDONTWRITEBYTECODE='1')
        path=EXTRA/f'engineering/{mode}_DSW_V2.log';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f:
            subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/s218_score_v2.py'),'--mode',mode,
                '--scope','dsw_v2','--steps','2','--world','1'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        run=EXTRA/f'workflow/scorers/{mode}_S20261027/dsw_v2';d=read(run/'COMPLETE.json');assert d['engineering_only']
        init=read(run/'INITIALIZATION.json');assert init['new_head_initialization_did_not_advance_original_RNG']
        for epoch in range(1,5):
            e=read(run/f'epoch{epoch}/COMPLETE.json');assert e['all_rank_weights_equal']
            assert all(__import__('math').isfinite(v) for v in e['gradient_audit'].values())
        results.append(dict(mode=mode,result=ref(run/'COMPLETE.json'),initialization=ref(run/'INITIALIZATION.json')))
        print('S218_DSW_MATCHED_TRAINING_PASS',mode,flush=True)
    import numpy as np,torch
    sys.path.insert(0,str(ROOT/'code'));from s218_score_v2 import proxies
    x=torch.tensor(np.random.default_rng(218).normal(size=(16,33,8)),dtype=torch.float64)
    s6,q8=proxies(x);p=x.sigmoid()
    direct=p[...,0]*p[...,1]*p[...,4]*p[...,6]*(5*p[...,3]+5*p[...,2]+2*p[...,7]+2*p[...,5])/14
    assert torch.allclose(q8.exp(),direct,atol=1e-14,rtol=1e-13)
    assert torch.equal(q8.argmax(-1),direct.argmax(-1))
    save(EXTRA/'DSW_TRAINING_ACCEPTANCE_V2.json',dict(status='PASS_S218_TWO_CONFIG_DSW_LOSS_GRADIENT_AND_READOUT',
        two_configs=results,Q8_stable_log_and_probability_order_equal=True,
        engineering_only=True,no_extra_A3_training=True,source=ref(ROOT/'code/s218_score_v2.py')))
if __name__=='__main__':main()
