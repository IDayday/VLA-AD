"""Frozen population panels: actual H/T errors, repaired coordinates and drift."""
from vp_common_v2 import *
import argparse,pickle,subprocess,fcntl
def worker(a):
    setup(f'diagnostic/{a.experiment}/{a.population}/{a.rank}')
    import torch,numpy as np
    from torch.nn import functional as F
    from vp_model_v3 import Model,Reader,load_cached_projector
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=Path(a.source) if a.source else ROOT/'runs'/a.experiment/'formal'/f"segment{read(ROOT/'selection'/a.experiment/'BEST_TUNE.json')['best']['segment']:02d}/COMPLETE.json"
    d=read(source);saved=torch.load(d['weights']['path'],map_location='cpu',weights_only=False,mmap=True)
    model=Model(saved['config']);model.restore_actor(saved['actor']);model.eval().requires_grad_(False);reader=Reader()
    bank=read(reader.bank);meta=read(NV/'resources/DATA.json')
    with np.load(Path(reader.bank).parent/f'{a.population}_ORACLE.npz') as z:reader.choice={int(i):int(k) for i,k in zip(z['indices'],z['choice'])}
    fit=read(read(B16/'resources/NEW_BASELINE.json')['fit']['path']);basis=pickle.loads(Path(fit['artifact']['path']).read_bytes())['basis'];assert basis.shape==(384,48)
    u=torch.as_tensor(np.array(basis,copy=True),dtype=torch.float32,device='cuda')
    panels=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels'][a.population]
    out=ROOT/'analysis/diagnostic'/a.experiment/a.scope/a.population;records=[]
    for panel,allindices in panels.items():
        if not isinstance(allindices,list):continue
        ids=allindices[:a.limit] if a.limit else allindices;ids=ids[a.rank::a.world]
        for i in ids:
            row=dict(meta['rows'][i],domain='REAL',identity='REAL|'+meta['rows'][i]['token']);item=reader.one(row)
            with torch.no_grad():
                h,_=model.hidden(item['features']);z=model.head.feature_encoder(h);z0=load_cached_projector(item['base'][None].cuda())
                teacher=z0+item['mask'][None,:,None].cuda()*item['teacher_delta'][None,None].cuda();error=z-teacher
                full=float(error.square().mean());parallel=float((error@u).square().sum()/error.numel());base_h=float((z0-teacher).square().mean())
                studentT=[];baseT=[]
                for noise in range(5):
                    plan=model.trajectory(h,item['aux'][None].cuda(),row['token'],noise);target=item['teacher_plans'][noise].cuda();base=torch.as_tensor(np.array(reader.plans[i,0,noise],copy=True),device='cuda')
                    def terr(p):return float(F.smooth_l1_loss(p[:,:2]/p.new_tensor([40.,10.]),target[:,:2]/p.new_tensor([40.,10.]))+.1*(1-torch.cos(p[:,2]-target[:,2])).mean())
                    studentT.append(terr(plan));baseT.append(terr(base))
                edited=item['mask'].cuda();unedited=~edited
                record=dict(index=i,token=row['token'],panel=panel,teacher_k=item['teacher_k'],H=full,Base_H=base_h,H_D48_contribution=parallel,H_perpendicular_contribution=max(0.,full-parallel),H_edited=float(error[:,edited].square().mean()) if edited.any() else 0.,H_unedited=float(error[:,unedited].square().mean()) if unedited.any() else 0.,
                    student_shift_RMS=float((z-z0).square().mean().sqrt()),T=float(np.mean(studentT)),Base_T=float(np.mean(baseT)),T_per_noise=studentT)
            records.append(record)
            save(out/'workers'/f'rank{a.rank:02d}_LIVE.json',dict(completed=len(records),time=stamp()),replace=True)
    save(out/'workers'/f'rank{a.rank:02d}_COMPLETE.json',dict(status='COMPLETE_VLM_DIAGNOSTIC_PANEL_RANK',records=records,source=ref(source),engineering_only=a.scope!='formal',only_diagnostics_teacher_not_used_to_select_checkpoint=True))
def pool(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    out=ROOT/'analysis/diagnostic'/a.experiment/a.scope/a.population;out.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(out/f'rank{rank:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--experiment',a.experiment,'--population',a.population,'--rank',str(rank),'--world','16','--scope',a.scope]
        if a.source:cmd+=['--source',a.source]
        if a.limit:cmd+=['--limit',str(a.limit)]
        children.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device)),log,rank))
    errors=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:errors.append([rank,rc])
    assert not errors,errors
    merge(a)
def merge(a):
    import numpy as np
    out=ROOT/'analysis/diagnostic'/a.experiment/a.scope/a.population;records=[]
    for j in range(16):records+=read(out/'workers'/f'rank{j:02d}_COMPLETE.json')['records']
    summaries=[]
    for panel in ['natural_512','extra_hard_S0_lt70']:
        rows=[r for r in records if r['panel']==panel];assert len(rows)==(512 if panel=='natural_512' else 128)
        fields={k:float(np.mean([r[k] for r in rows])) for k in ['H','Base_H','H_D48_contribution','H_perpendicular_contribution','T','Base_T','student_shift_RMS','H_edited','H_unedited']}
        summaries.append(dict(panel=panel,scenes=len(rows),**fields,H_error_absorbed=1-fields['H']/fields['Base_H'] if fields['Base_H'] else None,T_error_absorbed=1-fields['T']/fields['Base_T'] if fields['Base_T'] else None))
    save(out/'COMPLETE.json',dict(status='PASS_FROZEN_VLM_ERROR_DIAGNOSTIC_PANELS',population=a.population,summaries=summaries,records=records,not_population_PDMS_or_TEST_selection=True))
def dsw(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);worker(a)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['worker','pool','merge','dsw']);p.add_argument('--experiment',required=True);p.add_argument('--source',default='');p.add_argument('--population',choices=['TRAIN','TUNE','TEST'],default='TRAIN');p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--limit',type=int,default=0);a=p.parse_args();globals()[a.mode](a)
