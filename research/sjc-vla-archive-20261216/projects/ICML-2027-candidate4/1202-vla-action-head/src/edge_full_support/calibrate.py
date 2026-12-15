"""Refit only the value layer of a full-A G2 generator, then freeze deployable checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / 'src'))
from edge_proposals.model import ProposalHead

ROOT = TASK / 'runtime/edge-full-support'
PILOT = TASK / 'runtime/edge-own-support'
OLD = TASK / 'runtime/edge-proposal-transfer'
CONTRACT = TASK / 'research/edge-full-support-calibration.md'
PANEL = TASK / 'runtime/edge-priority-panel'
SEEDS = (271011,271012)
METHODS = ('soft-teacher','teacher-native-soft-mix','native-soft-mix','native-student')
EXTERNAL = ('original','teacher-native-soft-mix','native-soft-mix')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as out:
        intermediate=Path(out.name)
        try:
            data(out)
            out.flush()
            os.fsync(out.fileno())
            intermediate.replace(path)
        finally:
            intermediate.unlink(missing_ok=True)


def write(path, doc):
    atomic(path,lambda s:s.write((json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()))


def checkpoint(seed, method):
    if method=='original':
        return OLD/'full/trained/sft-g2'/f'winner-{seed}'/'weights.pt'
    return ROOT/'trained'/f'{method}-{seed}'/'weights.pt'


def model_from_weights(weights, expected=None):
    if expected and sha(weights)!=expected:
        raise ValueError(f'Changed deployed weights: {weights}')
    state=torch.load(weights,map_location='cpu',weights_only=True)
    model=ProposalHead(state['motion_templates'])
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False)


def load_policy(checkpoint_path,device):
    """The same FP32 single-action readout as the held-out native benchmarks."""
    model=model_from_weights(Path(checkpoint_path))
    @torch.inference_mode()
    def predict(z,query,aux):
        poses,logits=model(z.cpu(),query.cpu(),aux.cpu())
        choice=logits.sigmoid().mean(-1).argmax(1)
        return poses[torch.arange(len(poses)),choice]
    return predict


def capture_path(role,seed,smoke=False):
    if smoke:
        return PILOT/'smoke/release'/f'winner-{seed}'
    return ROOT/role/'sft-g2'/f'winner-{seed}'


def labels(seed,smoke):
    size=8 if smoke else 5120
    tokens=np.array(read(PANEL/'fit.json')[:size])
    teacher=OLD/'fit-labels/supervision.npz'
    if sha(teacher)!=read(teacher.with_name('labels.json'))['labels_sha256']:
        raise ValueError('Changed published FIT teacher supervision')
    with np.load(teacher) as z:
        order={t:i for i,t in enumerate(z['tokens'].astype(str))}
        idx=[order[t] for t in tokens]
        soft=z['teacher_value'][idx]
        native_teacher=z['native_value'][idx]
    student=[]
    receipts={}
    for v,field in [('v1','score'),('v2','score_no_ec')]:
        folder=(capture_path('fit',seed,True) if smoke else ROOT/'fit')/('native-'+v)
        signed=read(folder/'complete.json')
        native_tokens=np.load(folder/'tokens.npy').astype(str)
        identities=np.load(folder/'candidate_ids.npy')
        names=[f'{"release" if smoke else "sft-g2"}.{seed}.{slot}' for slot in range(64)]
        offset=identities[0].tolist().index(names[0])
        if (sha(folder/'metrics.npy')!=signed['files_sha256']['metrics.npy'] or not np.array_equal(native_tokens,tokens)
            or not np.array_equal(identities[:,offset:offset+64],np.tile(names,(len(tokens),1)))):
            raise ValueError('Actual full-generator native values are not aligned')
        student.append(np.asarray(np.load(folder/'metrics.npy',mmap_mode='r')[:,offset:offset+64,signed['metric_names'].index(field)],dtype=np.float32))
        receipts[v]=sha(folder/'complete.json')
    native_student=np.stack(student,-1)
    return {'soft-teacher':soft,'teacher-native-soft-mix':.5*soft+.5*native_teacher,
            'native-soft-mix':.5*soft+.5*native_student,'native-student':native_student},receipts


def train(seed,method,smoke=False):
    if torch.cuda.device_count()!=1:
        raise ValueError('One visible accelerator is required for an individual fitted critic')
    original=(OLD/'pilot-grid/release'/f'winner-{seed}'/'weights.pt') if smoke else checkpoint(seed,'original')
    prior=read(original.with_name('complete.json'))
    model=model_from_weights(original,prior['weights_sha256'])
    head=model.value.to('cuda').requires_grad_(True).train()
    folder=capture_path('fit',seed,smoke)
    capture=read(folder/'complete.json')
    if capture['weights_sha256']!=prior['weights_sha256'] or capture['latent_sha256']!=sha(folder/'latent.npy'):
        raise ValueError('Frozen candidate features differ from the full model')
    targets,native_receipts=labels(seed,smoke)
    x=torch.tensor(np.load(folder/'latent.npy'),device='cuda')
    y=torch.tensor(targets[method].copy(),dtype=torch.float32,device='cuda')
    size=len(x)
    if x.shape!=(size,64,224) or y.shape!=(size,64,2) or not torch.isfinite(y).all():
        raise ValueError('Incomplete classifier training observations')
    batch=min(size,64)
    epochs=2 if smoke else 12
    opt=torch.optim.AdamW(head.parameters(),lr=.00032,weight_decay=.015)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((size+batch-1)//batch),eta_min=.000032)
    losses=[]
    for epoch in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(size)
        total=torch.zeros((),device='cuda')
        for off in range(0,size,batch):
            index=torch.as_tensor(order[off:off+batch],device='cuda')
            logits=head(x[index]);truth=y[index]
            loss=.30*F.binary_cross_entropy_with_logits(logits,truth)-.15*(F.softmax(truth/.08,dim=1)*F.log_softmax(logits.sigmoid()/.08,dim=1)).sum(1).mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step();decay.step();total+=loss.detach()*len(index)
        losses.append(float(total)/size)
    head.cpu().eval()
    if smoke:
        reference=capture_path('fit',seed,True)/'critics'/method/'weights.pt'
        base=torch.load(reference,map_location='cpu',weights_only=True)
        if any(not torch.equal(t,base[k]) for k,t in head.state_dict().items()):
            raise ArithmeticError('Full-A calibration does not reproduce the corresponding true pilot update')
    out=ROOT/'engineering'/method if smoke else checkpoint(seed,method).parent
    out.mkdir(parents=True,exist_ok=True)
    weights=out/'weights.pt'
    atomic(weights,lambda f:torch.save(model.state_dict(),f))
    identity={'method':method,'seed':seed,'width':192,'rows':size,'epochs':epochs,'smoke':smoke,'base_sha256':sha(original),
              'contract_sha256':sha(CONTRACT),'source_sha256':sha(Path(__file__)),'native_receipts':native_receipts,'capture':sha(folder/'complete.json')}
    doc={'status':'FROZEN_FULL_GENERATOR_VALUE_CALIBRATION','identity':identity,'weights_sha256':sha(weights),'losses':losses}
    write(out/'complete.json',doc)
    return doc


def grid():
    host=socket.gethostname();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if (host not in ('dlc1y655hnd6ohva-master-0','dlch36bkb1sl1c3u-master-0') or os.environ.get('COMPUTE_POOL_NODE')!=host
            or torch.cuda.device_count()!=16 or len(set(devices))!=16):
        raise ValueError('Expected the assigned public 16-card node')
    configurations=[(m,s) for m in METHODS for s in SEEDS]
    def one(item):
        i,(method,seed)=item
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B',__file__,'train','--method',method,'--seed',str(seed)],env=env,check=True)
        weights=checkpoint(seed,method);proof=read(weights.with_name('complete.json'))
        if proof['identity']['rows']!=5120 or proof['weights_sha256']!=sha(weights):raise ValueError('Incomplete full critic')
        return f'{method}-{seed}',proof['weights_sha256']
    with ThreadPoolExecutor(8) as pool:
        weights=dict(pool.map(one,enumerate(configurations)))
    for seed in SEEDS:weights[f'original-{seed}']=sha(checkpoint(seed,'original'))
    write(ROOT/'trained/complete.json',{'methods':['original',*METHODS],'seeds':SEEDS,'weights':weights,'contract':sha(CONTRACT)})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['smoke','train','grid']);p.add_argument('--seed',choices=SEEDS,type=int);p.add_argument('--method',choices=METHODS);a=p.parse_args();torch.set_num_threads(1)
    if a.phase=='smoke':
        for method in METHODS:train(SEEDS[0],method,True)
        write(ROOT/'engineering/training.json',{'status':'FOUR_MATCHED_REAL_UPDATES_PARAMETER_EXACT','methods':METHODS,'rows':8,'contract':sha(CONTRACT)})
    elif a.phase=='grid':grid()
    else:train(a.seed,a.method)
