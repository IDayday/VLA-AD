"""Resume expired K9/K10 tasks using their unchanged numerical programs.

Completed ranks/chunks/checkpoints are retained; incomplete attempt directories
are archived explicitly. Only this extension's artifacts may be moved.
"""
from b13_common import *
import argparse,shutil

SMALL=ROOT/'stage4_il_v1_clean';EXT=SMALL/'extension_K9_K10_v1';WF=EXT/'workflow'
CODE=SMALL/'engineering_batch_feedback_v1/code';RESUME=EXT/'resume_20261105_v1'


def verify():
    check_code();proof=read(RESUME/'ORIGINAL_CODE.json')
    for item in proof['files']:assert sha(item['path'])==item['sha256'],item['path']


def task_folder():
    ident=os.environ['RECOG_POOL_TASK'];assert ident.startswith('b13_')
    out=RESUME/'attempts'/ident;out.mkdir(parents=True,exist_ok=True);return out


def archive(path,out):
    path=Path(path).resolve();assert path.is_relative_to(EXT) and path.exists()
    destination=out/'archive'/path.relative_to(EXT);assert not destination.exists()
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.move(str(path),str(destination))
    return dict(original=str(path),archived=str(destination))


def children(jobs,out,devices):
    running=[];errors=[]
    for name,args,device in jobs:
        log=(out/(name+'.log')).open('x')
        process=subprocess.Popen([sys.executable,'-u','-B',*map(str,args)],cwd=W,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
        running.append((name,process,log))
    while running:
        waiting=[]
        for name,process,log in running:
            rc=process.poll()
            if rc is None:waiting.append((name,process,log));continue
            log.close()
            if rc:errors.append(dict(name=name,returncode=rc))
        if errors:
            for name,process,log in waiting:process.terminate()
            for name,process,log in waiting:
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                log.close()
            raise RuntimeError(errors)
        running=waiting;time.sleep(2)


def prediction(a):
    verify();cfg=read(a.config);assert cfg['name'].startswith('IL_V1_EXT_')
    root=WF/'predictions'/cfg['name']/'formal';out=task_folder()
    if (root/'COMPLETE.json').exists():return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    archives=[];jobs=[];reused=[]
    for rank in range(16):
        folder=root/f'rank{rank:02d}'
        if (folder/'COMPLETE.json').exists():
            proof=read(folder/'COMPLETE.json');assert proof['rank']==rank and proof['world']==16
            assert sha(proof['result']['path'])==proof['result']['sha256'];reused.append(rank);continue
        if folder.exists():archives.append(archive(folder,out))
        jobs.append((f'rank{rank:02d}',[CODE/'b13_v1_prediction.py','rank','--config',a.config,'--scope','formal','--rank',rank,'--world',16],devices[rank]))
    if (root/'PREDICTED.npz').exists():archives.append(archive(root/'PREDICTED.npz',out))
    atomic(out/'RECOVERY.json',dict(time=stamp(),action='prediction',config=ref(a.config),archives=archives,reused_ranks=reused,numerical_program=ref(CODE/'b13_v1_prediction.py')),True)
    children(jobs,out,devices)
    subprocess.run([sys.executable,'-u','-B',str(CODE/'b13_v1_prediction.py'),'merge','--config',a.config,'--scope','formal','--world','16'],check=True,cwd=W)
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_RESUMED_PREDICTION_ATTEMPT',time=stamp(),result=ref(root/'COMPLETE.json')),True)


def training(a):
    verify();cfg=read(a.config);assert cfg['name'].startswith('IL_V1_EXT_')
    run=WF/'runs'/cfg['name']/'formal';out=task_folder()
    if (run/'COMPLETE.json').exists():return
    archives=[];completed=[]
    for n in range(1,5):
        folder=run/f'epoch{n}'
        if (folder/'COMPLETE.json').exists():completed.append(n)
        elif folder.exists():archives.append(archive(folder,out))
    launch=WF/'launches'/cfg['name']/'formal'
    if launch.exists():archives.append(archive(launch,out))
    assert completed==list(range(1,len(completed)+1))
    atomic(out/'RECOVERY.json',dict(time=stamp(),action='training',config=ref(a.config),archives=archives,
        completed_epochs_reused=completed,restart_epoch=len(completed)+1,
        numerical_program=ref(CODE/'b13_v1_train.py'),same_seed_initialization_exposure_and_optimizer_schedule=True),True)
    subprocess.run([sys.executable,'-u','-B',str(CODE/'b13_v1_launch.py'),'launch','--config',a.config],check=True,cwd=W)
    atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_RESUMED_TRAINING_ATTEMPT',time=stamp(),result=ref(run/'COMPLETE.json')),True)


def feedback(a):
    verify();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    folder=SMALL/f'library_batched_v1/K{a.K}/{a.label}/full';pool=folder/f'pools/{a.pool:02d}'
    if (pool/'COMPLETE.json').exists():return
    out=task_folder();jobs=[];reused=[];archives=[];dose={'L1':1.,'L15':1.5,'L2':2.}[a.label]
    for j in range(64):
        rank=a.pool*64+j;root=folder/f'workers/{rank:03d}'
        if (root/'COMPLETE.json').exists():
            proof=read(root/'COMPLETE.json');assert proof['rank']==rank and proof['scenes']==len(range(rank,115434,1024));reused.append(rank);continue
        for chunk in (root/'chunks').glob('*'):
            if chunk.is_dir() and not (chunk/'COMPLETE.json').exists():
                if any(chunk.iterdir()):
                    target=out/'archive_feedback'/chunk.relative_to(SMALL);target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.move(str(chunk),str(target));archives.append(dict(original=str(chunk),archived=str(target)))
        jobs.append((f'rank{rank:03d}',[CODE/'b13_il_v1_clean_library.py','worker','--K',a.K,'--dose',dose,'--scope','full','--rank',rank,'--world',1024],devices[j%16]))
    atomic(out/'RECOVERY.json',dict(time=stamp(),action='feedback',K=a.K,dose=dose,pool=a.pool,reused_complete_ranks=reused,archives=archives,
        unchanged_numerical_program=ref(CODE/'b13_il_v1_clean_library.py'),same_64_workers_16_devices_original_rank_assignment=True),True)
    children(jobs,out,devices)
    for j in range(64):assert read(folder/f'workers/{a.pool*64+j:03d}/COMPLETE.json')['status']=='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_RANK'
    atomic(pool/'COMPLETE.json',dict(status='COMPLETE_B13_MIXED_LIBRARY_FEEDBACK_POOL',time=stamp(),scope='full',pool=a.pool,K=a.K,dose=dose,
        original_IL=True,official_PDMS=True,resumed_after_system_expiry=True,attempt=ref(out/'RECOVERY.json')),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prediction','training','feedback']);p.add_argument('--config');p.add_argument('--K',type=int);p.add_argument('--label',choices=['L1','L15','L2']);p.add_argument('--pool',type=int);a=p.parse_args();globals()[a.action](a)
