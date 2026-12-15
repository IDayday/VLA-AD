"""Use the authors' PPU log-domain decision to bind source targets and record rounding diagnostics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from data import ROOT,TASK,WORLD,read,sha,teacher_values,write

sys.path.insert(0,str(TASK/'src/edge_world'))
from teacher import rank
from official_selection import V1,V2
SOURCE=TASK/'runtime/edge-full-controls/source-v1';FULL=ROOT/'full'

def exact(logits,device):
    with torch.inference_mode(),torch.cuda.device(device):
        result=[]
        for start in range(0,len(logits),256):
            batch=torch.from_numpy(np.ascontiguousarray(logits[start:start+256])).to(device=device,dtype=torch.float32)
            result.append(torch.stack([rank(batch,w).argmax(-1) for w in (V1,V2)],dim=1).cpu().numpy())
    return np.concatenate(result)

def run(smoke):
    raw=WORLD/'exports/full-fit';corrected=WORLD/'author-selection/full-fit';a,b=read(raw/'complete.json'),read(corrected/'complete.json');src=read(SOURCE/'complete.json')
    if (a['unified_sha256']!=sha(raw/'teacher.npz') or b['raw_npz_sha256']!=a['unified_sha256'] or b['selected_sha256']!=sha(corrected/'selected.npz')
        or b['weights']!=[list(V1),list(V2)] or b['archived_selection_exactly_reproduced'] is not True):raise ValueError('Canonical merged source does not verify')
    with np.load(raw/'teacher.npz') as z,np.load(corrected/'selected.npz') as c:
        tokens=z['tokens'].astype(str);top=c['selected'].astype(np.int64)
        if len(set(tokens))!=72075 or not np.array_equal(c['tokens'].astype(str),tokens):raise ValueError('Invalid merged source order')
        if smoke:
            rows=np.array([0,1,2,3,int(np.flatnonzero(tokens=='635ff25d746757de')[0])]);x=z['logits'][rows]
            measured=exact(x,torch.device('cuda:0'))
            if not np.array_equal(measured,top[rows]):raise ValueError('DSW did not reproduce the known near-tie author decision')
            vals=teacher_values(x);diff=vals.max(1)-np.take_along_axis(vals,top[rows,None,:],1)[:,0]
            write(FULL/'binding-near-tie.json',{'tokens':tokens[rows].tolist(),'device_winners':measured.tolist(),'native_author_exact':True,
                                              'normalized_real_score_delta':diff.tolist(),'canonical_sha256':b['selected_sha256']})
            return
        host=socket.gethostname()
        if host!='dlch36bkb1sl1c3u-master-0' or os.environ.get('COMPUTE_POOL_NODE')!=host or torch.cuda.device_count()!=16:
            raise ValueError('Full teacher binding requires the assigned release 16-card node')
        logits=z['logits'];poses=z['proposals'];splits=np.array_split(np.arange(len(tokens)),16)
        with ThreadPoolExecutor(16) as pool:
            native=np.concatenate(list(pool.map(lambda it:exact(logits[it[1]],torch.device('cuda',it[0])),enumerate(splits))))
        if not np.array_equal(native,top):raise ValueError(f'Formal PPU sampled an incorrect canonical slot: {(native!=top).sum(0)}')
        if not all(np.array_equal(poses[np.arange(len(tokens)),top[:,v]],c[name]) for v,name in enumerate(('v1_plan','v2_plan'))):raise ValueError('Selected physical trajectories differ from author output')
    for name in ('token.npy','fit-rows.npy'):
        if sha(SOURCE/name)!=src['files_sha256'][name]:raise ValueError('Full-A supervision roster changed')
    wanted=np.load(SOURCE/'token.npy')[np.load(SOURCE/'fit-rows.npy')].astype(str);lookup={t:i for i,t in enumerate(tokens)};index=np.array([lookup[t] for t in wanted])
    if len(index)!=len(tokens) or len(set(index.tolist()))!=len(tokens):raise ValueError('Teacher/decoder inputs are not a full bijection')
    vals=teacher_values(logits)
    if not np.isfinite(poses).all() or not np.isfinite(vals).all():raise ValueError('Nonfinite public supervision')
    diff=vals.max(1)-np.take_along_axis(vals,top[:,None,:],axis=1)[:,0]
    with TemporaryDirectory(dir=FULL,prefix='.author-bound-') as tmp:
        stage=Path(tmp)/'labels';stage.mkdir();np.save(stage/'poses.npy',poses[index]);np.save(stage/'values.npy',vals[index]);np.save(stage/'selected.npy',top[index]);np.save(stage/'tokens.npy',wanted)
        out={'status':'FULL_A_AUTHOR_SUPERVISION_BOUND','rows':len(tokens),'files':{p.name:sha(p) for p in stage.glob('*.npy')},'observation_roster_sha256':sha(SOURCE/'complete.json'),
             'merged_teacher_receipt_sha256':sha(raw/'complete.json'),'author_selection_receipt_sha256':sha(corrected/'complete.json'),
             'canonical_ppu_all_rows_exact':True,'physical_devices':16,'real_normalized_difference_max':diff.max(0).tolist(),
             'normalized_nonzero_count':(diff>0).sum(0).tolist(),'legacy_tolerance_exceeded_per_protocol':(diff>2.e-6).sum(0).tolist(),
             'scope':'The published log-domain PPU selects the pose. Continuous soft labels retain the registered normalized real formula.'}
        write(stage/'complete.json',out);stage.rename(FULL/'labels')
    print(json.dumps(out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.smoke)
