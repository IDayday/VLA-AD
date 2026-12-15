"""Optimize the same joint reference with loss at the reference or actual command."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic

import numpy as np
import torch

from bc_g2_teacher_training import DEVKIT_PYTHON, digest_indices, load_resident
from bc_expand import initial
from executed_readout import ARMS, BC, Actor, audit, legal, output, trajectory_loss
from executed_readout_source import OUT, FROZEN, batch, inputs, freeze, digest, read, SEEDS, verify, write

NODE='dlc1y655hnd6ohva'


def cache(smoke):
    home=OUT/('smoke-menu' if smoke else 'menu')
    receipt=read(home/'complete.json')
    if receipt['source_frozen']!=digest(FROZEN):
        raise ValueError('Physical and frozen training menu differ')
    out={}
    for k in receipt['files']:
        path=home/f'{k}.npy'
        verify(path,receipt['files'][k])
        out[k]=np.load(path,mmap_mode='r',allow_pickle=False)
    return receipt,out


def optimizers(proof,device):
    started=[initial(seed,device,{'seed_initial':proof['all_initial_reference_and_optimizer_states']}) for seed in SEEDS]
    return [x[0] for x in started],[x[1] for x in started]


def train(arm,smoke):
    freeze()
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!='PPU-ZW810E':
        raise ValueError('One actual PPU for the whole three-student group')
    if not smoke and socket.gethostname()!=NODE+'-master-0':
        raise ValueError('Run the formal four arms on their only authorized training node')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    proof=read(FROZEN)
    _,target,observation=inputs()
    menu,act=cache(smoke)
    size=menu['rows']
    location=OUT/('smoke' if smoke else 'trained')/arm
    location.mkdir(exist_ok=True,parents=True)
    result=location/'complete.json'
    identity={'arm':arm,'source':digest(FROZEN),'original_proposal_distribution':menu['files']['poses'],
              'frozen_scores':menu['files']['scores'],'smoke':smoke,'program':digest(Path(__file__))}
    if result.is_file():
        old=read(result)
        if old['identity']!=identity:
            raise ValueError('Existing matched training output differs')
        for tag,sha in old['weights'].items():
            verify(location/f'{tag}.pt',sha)
        return
    models,opt=optimizers(proof,device)
    params=[parameter for model in models for parameter in model.parameters()]
    core=Actor(BC).core
    selected=act['indices']
    expected_idx=np.arange(proof['original_rows_per_arm'])
    if not smoke and not np.array_equal(selected,expected_idx):
        raise ValueError('Matched formal source order changed')
    order=np.arange(size) if smoke else np.random.default_rng(proof['source_sequence']).permutation(size)
    if smoke:
        residence=dict(zip(('z','query','aux'),(x.to(device) for x in batch(observation,selected)),strict=True))
    else:
        residence=load_resident(device)
    teacher_or_recorded,supervision=arm.split('-')
    labels=torch.from_numpy(target[teacher_or_recorded][selected]).to(device)
    allowed,tie=legal(act['scores'])
    begin=monotonic()
    monitored=[]
    for lo in range(0,size,proof['same_batch']):
        ids=order[lo:lo+proof['same_batch']]
        loc=torch.from_numpy(ids).to(device)
        z,q,aux=(residence[key][loc] for key in ('z','query','aux'))
        for optimizer in opt:
            optimizer.zero_grad(set_to_none=True)
        refs=[model(z,q,aux) for model in models]
        r,a,picked=output(np.asarray(act['poses'][ids]),allowed[ids],tie[ids],refs,core)
        desired=labels[loc]
        losses={'reference':trajectory_loss(r,desired),'executed':trajectory_loss(a,desired)}
        losses[supervision].backward()
        grad=torch.nn.utils.clip_grad_norm_(params,max_norm=1.,error_if_nonfinite=True)
        for optimizer in opt:
            optimizer.step()
        observed=r.detach().cpu().numpy()
        issued=a.detach().cpu().numpy()
        if smoke or lo%(32*64)==0:
            exact=audit(act['poses'][ids],act['scores'][ids],observed,issued,picked)
        else:
            exact=None
        shifted=np.linalg.norm(issued[...,:2]-act['commands'][ids,...,:2],axis=-1).mean(-1)
        d=np.linalg.norm(observed[...,:2]-act['references'][ids,...,:2],axis=-1).mean(-1)
        monitored.append({'used_rows':len(ids),'gradient_norm_before_clip':float(grad),
             'reference_loss':float(losses['reference'].detach()),'issued_loss':float(losses['executed'].detach()),
             'changed_discrete_slots_vs_original_cpu_actor':int((picked!=act['base_index'][ids]).sum()),
             'mean_reference_displacement_m':float(np.mean(d)),'mean_executed_displacement_m':float(np.mean(shifted)),
             'exact_forward_comparison_max_abs':exact})
    if len(monitored)!=(1 if smoke else proof['same_updates']) or any(row['gradient_norm_before_clip']<=0 for row in monitored):
        raise ValueError('Required real gradient updates are missing')
    model_files={}
    for seed,model in zip(SEEDS,models,strict=True):
        artifact=location/f'{seed}.pt'
        tmp=artifact.with_suffix('.pending.pt')
        torch.save(model.state_dict(),tmp)
        tmp.replace(artifact)
        model_files[str(seed)]=digest(artifact)
    values={k:float(np.mean([m[k] for m in monitored])) for k in monitored[0] if k!='exact_forward_comparison_max_abs'}
    first=monitored[0]
    last=np.sum([m['changed_discrete_slots_vs_original_cpu_actor'] for m in monitored])
    write(location/'step-trace.json',monitored)
    write(result,{'identity':identity,'weights':model_files,'trace':digest(location/'step-trace.json'),
          'sorted_exposure_order':digest_indices(selected[order]),'seen_rows':len(order),'update_count':len(monitored),
          'average_step':values,'first_step':first,'total_changed_slots_vs_original':int(last),
          'seconds_after_cache':monotonic()-begin,'peak_allocated_ppu_bytes':torch.cuda.max_memory_allocated(),
          'target_tokens':target['tokens'][selected[order]].tolist() if smoke else None})
    print(arm,len(monitored),values,flush=True)


def launch():
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(set(devices))!=16 or torch.cuda.device_count()!=16 or socket.gethostname()!=NODE+'-master-0':
        raise ValueError('The formal task is bound to the full 16 physical cards of its selected node')
    def worker(assigned):
        gpu,method=assigned
        out=OUT/'trained'/method
        out.mkdir(exist_ok=True,parents=True)
        with (out/'launched.log').open('a') as f:
            subprocess.run([DEVKIT_PYTHON,'-Bu',__file__,'train',method],cwd=OUT.parents[2],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2'),
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(ARMS)) as workers:
        list(workers.map(worker,zip(devices[:4],ARMS,strict=True)))
    folder=OUT/'trained'
    reports={arm:read(folder/arm/'complete.json') for arm in ARMS}
    if len({(r['sorted_exposure_order'],r['seen_rows'],r['update_count']) for r in reports.values()})!=1:
        raise ValueError('Matched 2×2 exposure or update order differs')
    write(folder/'complete.json',{'actual_physical_allocation':16,'active_training_cards':4,
         'four_matched_arms':{arm:digest(folder/arm/'complete.json') for arm in ARMS},
         'same_order':reports[ARMS[0]]['sorted_exposure_order'],'same_exposures':reports[ARMS[0]]['seen_rows'],
         'same_updates':reports[ARMS[0]]['update_count']})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','launch','smoke'))
    p.add_argument('arm',choices=ARMS,nargs='?')
    args=p.parse_args()
    if args.mode=='launch':
        launch()
    elif args.mode=='smoke':
        for name in ARMS:
            train(name,True)
    else:
        train(args.arm,False)
