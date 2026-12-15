"""Two six-head F configurations on true DSW raw synthetic fixtures, sequentially."""
from s215_common_v1 import *
import fcntl,socket,subprocess
if __name__=='__main__':
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);records=[]
        for kind in ['REAL_EXTRA','SYN_EXTRA']:
            cfg=ROOT/'S217_score_aux/configs'/(kind+'.json');folder=ROOT/'S217_score_aux/engineering';folder.mkdir(parents=True,exist_ok=True)
            with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            with (folder/(kind+'_DSW_V1.log')).open('x') as log:
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/s217_extra_score_v1.py'),
                    '--config',str(cfg),'--scope','dsw_v1','--steps','2','--rank','0','--world','1'],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            run=ROOT/'S217_score_aux/workflow/scorers'/f'S217_{kind}_S20261027/dsw_v1';d=read(run/'COMPLETE.json')
            assert d['engineering_only'] and d['no_A3_training'] and d['extra_steps_added']==0
            init=read(run/'INITIALIZATION.json');assert init['extra_kind']==kind and init['beta']==.25
            for epoch in range(1,5):
                row=read(run/f'epoch{epoch}/COMPLETE.json');assert row['extra_exposed']==2 and row['exposed']==128
                assert row['all_rank_weights_equal'] and row['trace'][0]['extra_component']>0
            records.append(ref(run/'COMPLETE.json'));print('S217_MATCHED_EXTRA_F_DSW_PASS',kind,flush=True)
        save(ROOT/'resources/S217_EXTRA_F_DSW_ACCEPTANCE_V1.json',dict(status='PASS_REAL_AND_SYNTHETIC_EXTRA_BCE_F_DSW',
            rows=records,source=ref(ROOT/'code/s217_extra_score_v1.py'),same_main_exposure_and_optimizer_steps=True,
            no_extra_ranking_or_A3_training=True,engineering_only=True))
