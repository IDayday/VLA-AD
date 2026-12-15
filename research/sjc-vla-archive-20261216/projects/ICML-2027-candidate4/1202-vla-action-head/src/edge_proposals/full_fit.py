"""Fit full-A World4Scorer-supervised Edge heads with matched baselines and fixed readout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'edge_full_controls'), str(HERE.parent)]
from features import bound_train, verified_npy
from source import SOURCE, TASK, read, sha
from train import atomic_file, exposure, json_file
from direct_actor import trajectory_loss
from edge_proposals.data import ROOT, SEEDS, WORLD
from edge_proposals.model import ProposalHead, anchors, loss as set_loss
from edge_student.model import TrajectoryHead

OUT = ROOT / 'full'
LABELS = OUT / 'labels'
PILOT = ROOT / 'pilot-evaluation'
CONTRACT = TASK / 'research/edge-world-full-student.md'
BONES = ('release', 'sft-g2')
POINTS = ('point-v1', 'point-v2', 'point-v1-demo')
POINT_SEEDS = (270991, 270992, 270993)
TARGETS = dict(zip(BONES, ('dlch36bkb1sl1c3u-master-0', 'dlc1y655hnd6ohva-master-0'), strict=True))


def eligible():
    a, b = [read(PILOT / role / 'summary.json')['by_bone'] for role in ('design', 'confirm')]
    result = {}
    for bone in BONES:
        candidates = []
        for method in ('set-teacher', 'set-native'):
            for protocol in ('v1', 'v2'):
                design, confirm = a[bone][method][protocol], b[bone][method][protocol]
                baseline = b[bone]['single-world'][protocol]['by_seed']
                if design['minus_single_pp'] > 0 and all(x > y for x,y in zip(confirm['by_seed'], baseline, strict=True)):
                    candidates.append(method)
                    break
        if candidates:
            best = max(candidates, key=lambda m: sum(a[bone][m][p]['mean_pp'] for p in ('v1', 'v2')))
            result[bone] = ['winner', best]
        else:
            result[bone] = []
    return result


def arms(bone, family):
    if family == 'point':
        return [(method, seed) for method in POINTS for seed in POINT_SEEDS]
    return [(method, seed) for method in eligible()[bone] for seed in SEEDS]


def read_labels(mapped, data, device, method):
    proof = read(LABELS / 'complete.json')
    if proof['status'] != 'FULL_A_AUTHOR_SUPERVISION_BOUND' or proof['observation_roster_sha256'] != sha(SOURCE / 'complete.json'):
        raise ValueError('Missing full author binding')
    def array(name):
        path = LABELS / (name + '.npy')
        if sha(path) != proof['files'][path.name]:
            raise ValueError(f'Changed full teacher array {path}')
        return np.load(path, mmap_mode='r')
    tokens = array('tokens')
    if not np.array_equal(tokens, mapped.tokens):
        raise ValueError('Full FIT row relabeling')
    poses, top = array('poses'), array('selected')
    output = {'aux': torch.from_numpy(np.array(verified_npy(SOURCE, data, 'fit-aux.npy'), copy=True)).to(device)}
    if method in POINTS:
        chosen = top[:, int(method == 'point-v2')]
        output['target'] = torch.from_numpy(poses[np.arange(len(tokens)), chosen]).to(device)
        if method == 'point-v1-demo':
            output['gt'] = torch.from_numpy(np.array(verified_npy(SOURCE, data, 'gt.npy'), copy=True)).to(device)
    else:
        for key, arr in [('poses', poses), ('top', top), ('values', array('values'))]:
            output[key] = torch.from_numpy(np.array(arr, copy=True)).to(device)
        if method == 'set-native':
            components = []
            for protocol in ('v1', 'v2'):
                root = WORLD / 'full-native'
                file = root / (protocol + '-returns.npz')
                if read(root / (protocol + '-complete.json'))['sha256'] != sha(file):
                    raise ValueError('Changed native returns')
                with np.load(file) as z:
                    ids = np.searchsorted(z['tokens'], tokens)
                    if not np.array_equal(z['tokens'][ids], tokens):
                        raise ValueError('Missing native teacher slot outcome')
                    components.append(z['values'][ids])
            output['native'] = torch.from_numpy(np.stack(components, -1)).to(device)
    return output


def basis(aux, poses):
    # Accumulate the small exact sufficient statistics before solving. Avoid a 72k x 2048 FP64 temporary.
    from edge_proposals.model import features, encode
    gram = torch.zeros(23, 23, dtype=torch.float64, device=aux.device)
    rhs = torch.zeros(23, 64 * 8 * 4, dtype=torch.float64, device=aux.device)
    for a, t in zip(aux.split(256), poses.split(256), strict=True):
        x = features(a).double()
        gram += x.T @ x
        rhs += x.T @ encode(t).double().flatten(1)
    ridge = gram.diagonal().clamp_min(len(aux)*1e-5) * .01
    ridge[0] = 1e-7
    return torch.linalg.solve(gram + torch.diag(ridge), rhs).float().reshape(23,64,8,4)


def create_model(method, templates=None):
    return TrajectoryHead(192) if method in POINTS else ProposalHead(templates)


def objective(model, method, batch, order, z, q):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=z.is_cuda):
        output = model(z, q, batch['aux'][order])
        if method in POINTS:
            result = trajectory_loss(output, batch['target'][order])
            if method == 'point-v1-demo':
                result = .8 * result + .2 * trajectory_loss(output, batch['gt'][order])
            return result
        poses, logits = output
        return set_loss(method, poses, logits, batch['poses'][order], batch['top'][order], batch['values'][order],
                        batch['native'][order] if method == 'set-native' else None)


@torch.inference_mode()
def deployed(model, method, z, query, aux):
    output = model(z, query, aux)
    if method in POINTS:
        return output
    poses, logits = output
    choice = logits.sigmoid().mean(-1).argmax(1)
    return poses[torch.arange(len(poses), device=poses.device), choice]


def trained(bone, method, seed):
    return OUT / 'trained' / bone / f'{method}-{seed}'


def fit(bone, method, seed):
    if socket.gethostname() != TARGETS[bone] or torch.cuda.device_count() != 1:
        raise ValueError('Full student training needs one assigned card per lane')
    d = torch.device('cuda:0')
    mapped, _, source, feature_sha = bound_train(bone, 'fit')
    n, point = len(mapped.tokens), method in POINTS
    bsize, epochs, clip = (32 if point else 64), 12, (1. if point else 5.)
    steps = (n + bsize - 1) // bsize
    folder = trained(bone,method,seed)
    folder.mkdir(parents=True, exist_ok=True)
    final, latest, weights = [folder / key for key in ('complete.json','checkpoint.pt','weights.pt')]
    ident = {'backbone':bone,'method':method,'seed':seed,'rows':n,'steps':steps*epochs,'batch':bsize,'contract_sha256':sha(CONTRACT),
             'teacher_sha256':sha(LABELS/'complete.json'),'feature_sha256':feature_sha,'src_sha256':sha(Path(__file__)),
             'model_sha256':sha(HERE/'model.py'),'direct_model_sha256':sha(HERE.parent/'edge_student/model.py')}
    if final.is_file():
        proof = read(final)
        if proof['identity'] != ident or proof['weights_sha256'] != sha(weights):
            raise ValueError('Existing world-student training differs')
        return proof
    start = monotonic()
    batch = read_labels(mapped,source,d,method)
    cache = mapped.resident(d)
    torch.manual_seed(seed)
    model = create_model(method, None if point else basis(batch['aux'],batch['poses'])).to(d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00032, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps*epochs, eta_min=.000032)
    history = []
    if latest.is_file():
        ck = torch.load(latest,map_location=d,weights_only=True)
        if ck['identity'] != ident:
            raise ValueError('Checkpoint source changed')
        model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); schedule.load_state_dict(ck['schedule'])
        history = ck['history']
    for epoch in range(len(history),epochs):
        order = exposure(n,seed,epoch)
        total = torch.zeros((),device=d)
        for i in range(0,n,bsize):
            ids = torch.as_tensor(order[i:i+bsize],device=d)
            ir = cache['storage_order'][ids]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model,method,batch,ids,cache['z'][ir],cache['query'][ir]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
            optimizer.step(); schedule.step()
            total += len(ids)*loss.detach()
        history.append({'epoch':epoch+1,'loss':float(total)/n,'rows':n,'steps':steps})
        checkpoint = {'identity':ident,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'schedule':schedule.state_dict(),'history':history}
        atomic_file(latest,lambda f:torch.save(checkpoint,f)); print(history[-1],flush=True)
    atomic_file(weights,lambda f:torch.save(model.state_dict(),f))
    proof = {'status':'FULL_A_WORLD_STUDENT_FROZEN','identity':ident,'weights_sha256':sha(weights),'history':history,
             'seconds':monotonic()-start,'peak_bytes':torch.cuda.max_memory_allocated(d)}
    json_file(final,proof)
    return proof


def grid(bone,family):
    host = socket.gethostname(); devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if host != TARGETS[bone] or os.environ.get('COMPUTE_POOL_NODE') != host or torch.cuda.device_count()!=16 or len(set(devices))!=16:
        raise ValueError('Full source student grid requires the assigned 16-card DLC')
    runs = arms(bone,family)
    def launch(item):
        lane,(method,seed) = item
        folder = trained(bone,method,seed); folder.mkdir(parents=True,exist_ok=True)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=devices[lane],OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
        with (folder/'train.log').open('a') as log:
            subprocess.run([sys.executable,'-B',__file__,'fit',bone,'--method',method,'--seed',str(seed)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        proof=read(folder/'complete.json')
        if proof['identity']['rows']!=72075 or proof['weights_sha256']!=sha(folder/'weights.pt'):
            raise ValueError('Unverified full-A weights')
        return f'{method}-{seed}',proof['weights_sha256']
    with ThreadPoolExecutor(max_workers=max(1,len(runs))) as workers:
        weights=dict(workers.map(launch,enumerate(runs)))
    root=OUT/'trained'/bone; root.mkdir(parents=True,exist_ok=True)
    json_file(root/(family+'-complete.json'),{'status':'FULL_WORLD_GRID_FROZEN','bone':bone,'family':family,'weights':weights,
                                              'contract_sha256':sha(CONTRACT),'devices_used':len(runs)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['fit','grid']);p.add_argument('bone',choices=BONES)
    p.add_argument('--method');p.add_argument('--seed',type=int);p.add_argument('--family',choices=['point','sets'])
    a=p.parse_args()
    fit(a.bone,a.method,a.seed) if a.action=='fit' else grid(a.bone,a.family)
