"""DSW engineering-only runtime check using existing accepted main-bank data."""
from pathlib import Path
import os,sys,json,subprocess,socket,fcntl,datetime
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
def read(p):return json.loads(Path(p).read_text())
def main():
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    cp=ROOT/'configs/ENGINEERING_WIRING_BATCH2.json';cfg=read(cp);workflow=Path(cfg['workflow_root']);name=cfg['name']
    a3=read(workflow/'runs'/name/'wiring_DSW/COMPLETE.json');assert a3['engineering_only']
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),PYTHONPATH=str(B16/'frozen/train_v1'))
    log=ROOT/'logs/ENGINEERING_WIRING_F_BATCH2.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as f:
        subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/measured_kernel_v1.py'),'--kernel',str(B16/'code/score_ddp.py'),
            '--config',str(cp),'--scope','wiring_DSW','--prediction-scope','formal','--steps','1','--rank','0','--world','1'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    scorer=read(workflow/'scorers'/name/'wiring_DSW/COMPLETE.json');assert scorer['engineering_only']
    for kind,exposure in [('runs',2),('scorers',64)]:
        for epoch in range(1,5):
            d=read(workflow/kind/name/'wiring_DSW'/f'epoch{epoch}/COMPLETE.json');assert d['exposed']==exposure and any(x['gradient']>0 for x in d['trace'])
    path=ROOT/'resources/DSW_RUNTIME_WIRING_GATE_V1.json'
    with path.open('x') as f:json.dump(dict(status='PASS_DSW_MEASUREMENT_WRAPPER_FORWARD_BACKWARD_AND_CHECKPOINT_WIRING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        A3_single_card_global_batch=2,F_single_card_global_batch=64,formal_A3_global_batch_unchanged=32,
        source='existing accepted original main bank, not random-bank feedback',not_a_scientific_random_bank_result=True,
        own_random_labels_DSW_and_actual16_gates_still_required=True),f,indent=2);f.write('\n')
    print('B16_RANDOM_DIFF_DSW_RUNTIME_WIRING_PASS',flush=True)
if __name__=='__main__':main()
