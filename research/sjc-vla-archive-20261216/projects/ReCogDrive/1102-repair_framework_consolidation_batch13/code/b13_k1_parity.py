"""Strengthen existing K1 gates: serial versus batched real candidate behaviour."""
from b13_common import *
from b13_k1_feedback import BASE,root,source,specs,FIELDS,gate as original_gate
import argparse,concurrent.futures,multiprocessing


def summarize(rows):
    assert rows and all(row['discrete_equal'] for row in rows)
    trajectory=max(row['maximum_trajectory_error'] for row in rows)
    score=max(row['maximum_PDMS_error'] for row in rows)
    assert trajectory<2e-4 and score<=.001,(trajectory,score)
    return dict(scenes=len(rows),maximum_trajectory_error=trajectory,maximum_PDMS_error=score,
        collision_and_drivable_discrete_equal=True)


def worker(a):
    environment('K1_candidate_parity/'+a.scope+'/'+str(a.rank));check_code()
    import numpy as np,torch
    from b13_il_library import Inputs
    from b10_driver_teacher import load_head,sample_chain
    from b13_strength_collect import score,score_init
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    path=root(a.scope)/f'workers/{a.rank:03d}/chunks/0000/COMPLETE.json';saved=read(path)
    menu=specs(source(a.scope));assert saved['candidate_menu']==menu
    with np.load(saved['result']['path']) as pack:
        index=int(pack['indices'][0]);trajectory=np.array(pack['trajectories'][0]);values=np.array(pack['components'][0]);deltas=np.array(pack['delta'][0])
    # Fixed translation, affine OT, and the largest nonlinear map; include Base.
    columns=[0]+[next(j+1 for j,s in enumerate(menu) if s['operator'].startswith(prefix)) for prefix in ['mean','ot','mlp512']]
    case=read(BASE/'CASES.json')['cases'][index];metric=case['metric_cache'];legacy='/mnt/sjc_workspace/ReCogDrive/'
    if metric.startswith(legacy):metric=str(W/metric[len(legacy):])
    data=Inputs(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_z/COMPLETE.json').one(index)
    z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda')[None,:,None].float();aux=torch.tensor(data['aux'],device='cuda')[None]
    head=load_head().requires_grad_(False);records=[];maximum=0.
    with torch.no_grad():
        for k in columns:
            edited=z+mask*torch.tensor(deltas[k],device='cuda')[None,None]
            for noise in range(5):
                plan=sample_chain(head,edited,aux,case['token'],noise=noise)[1].cpu().numpy()
                maximum=max(maximum,float(np.max(np.abs(plan-trajectory[k,noise]))))
                records.append(dict(arm=str(k),seed_index=noise,trajectory=plan.tolist()))
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
        feedback=scoring.submit(score,dict(token=case['token'],metric_cache=metric,metric_sha256=sha(metric),
            scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=records)).result(timeout=1800)
    assert len(feedback)==len(columns)*5
    maximum_score=0.;discrete=True
    for record in feedback:
        k=int(record['arm']);noise=int(record['seed_index']);r=record['score']
        maximum_score=max(maximum_score,100*abs(r['score']-values[k,noise,0]))
        for field in ['no_at_fault_collisions','drivable_area_compliance']:
            discrete=discrete and r[field]==values[k,noise,FIELDS.index(field)]
    result=dict(index=index,rank=a.rank,scope=a.scope,columns=columns,noise_indices=list(range(5)),
        maximum_trajectory_error=maximum,maximum_PDMS_error=maximum_score,discrete_equal=bool(discrete),
        saved_feedback=ref(path),actual_physical_device=torch.cuda.get_device_name(0))
    summarize([result]);atomic(root(a.scope)/f'parity_v1/rank{a.rank:02d}/COMPLETE.json',dict(status='PASS_B13_K1_SERIAL_BATCHED_REAL_BEHAVIOUR_PARITY',time=stamp(),**result),True)


def main(a):
    check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');count=1 if a.scope.startswith('DSW') else 16
    assert len(devices)==count;folder=root(a.scope)/'parity_v1';folder.mkdir(parents=True,exist_ok=True);children=[]
    for rank,device in enumerate(devices):
        log=(folder/f'rank{rank:02d}.log').open('x')
        child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
    failures=[]
    for child,log,rank in children:
        rc=child.wait();log.close()
        if rc:failures.append(dict(rank=rank,returncode=rc))
    assert not failures,failures
    rows=[read(folder/f'rank{r:02d}/COMPLETE.json') for r in range(count)]
    summary=summarize(rows);assert len({r['index'] for r in rows})==count
    atomic(folder/'COMPLETE.json',dict(status='PASS_B13_K1_SCOPE_SERIAL_BATCH_PARITY',time=stamp(),scope=a.scope,
        ranks=count,GPUs=count,one_serial_validation_process_per_GPU=True,**summary),True)
    # Publish the original gate/status only after both coverage and real-behaviour
    # parity have passed. Its numerical workers and full-feedback dependencies stay.
    original_gate(a)
    atomic(folder/'RELEASE.json',dict(status='PASS_B13_K1_STRONGER_ENGINEERING_GATE_RELEASED',time=stamp(),
        parity=ref(folder/'COMPLETE.json'),coverage_gate=ref(root(a.scope)/'GATE.json')),True)
    print('K1_SERIAL_BATCH_REAL_PDMS_PARITY_PASS',a.scope,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['main','worker']);p.add_argument('--scope',required=True,
        choices=['DSWCAL','real16CAL','DSWfull','real16full']);p.add_argument('--rank',type=int,default=0);a=p.parse_args();globals()[a.action](a)
