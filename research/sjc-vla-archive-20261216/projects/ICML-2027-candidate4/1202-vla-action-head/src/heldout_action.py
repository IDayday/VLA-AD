"""Seal action identities, then expose only E-label shards to independent blind predictors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

from adaptive_metric_data import MENU, LABEL, PROTOCOLS, embed
from features_data import TASK
from features_pack import sha
from heldout_action_math import BITS, METHODS, TIE, predict

CONTRACT=TASK/'research/heldout-action-contract.md'
LOCK=TASK/'records/heldout-action-contract-lock.json'
CONDS=('random_id','geometry_block')
CELLS=tuple(f'{u}-fold{f}-{v}' for u in CONDS for f in (0,1) for v in PROTOCOLS)
PAIR_SEED=270481
SPLIT_SEED=270884
RANDOM_SEED=270889
SHUFFLE_SEED=270893


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path,data):
    with Path(path).open('x') as f:
        json.dump(data,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2); f.write('\n')


def local(path):
    p=Path(path).resolve()
    for root in (TASK/'runtime',TASK/'records',TASK/'results'):
        if p.is_relative_to(root) and p!=root and p.relative_to(root).parts[0].startswith(('heldout_action','heldout-action')):
            return p
    raise ValueError('Provide a new task-local heldout-action* output')


def lock_contract():
    doc=read(LOCK); expected=sha(CONTRACT)
    if doc['status']!='frozen_before_any_new_score_analysis' or doc['sha256']!=expected:
        raise ValueError('The held-out TRAIN action contract is not the locked pre-analysis text')
    return expected


@contextmanager
def stage(dest):
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    pending=dest.with_name(f'{dest.name}-pending-{uuid4().hex}'); pending.mkdir()
    try:
        yield pending
        pending.rename(dest)
    finally:
        if pending.exists(): shutil.rmtree(pending)


def archive(path,**arrays):
    with Path(path).open('xb') as f: np.savez_compressed(f,**arrays)


def stable_hash(*items):
    return hashlib.sha256('|'.join(map(str,items)).encode()).digest()


def fold_identity(cell):
    if cell not in CELLS: raise ValueError('Unknown sealed condition/fold/protocol')
    condition,fold,protocol=cell.split('-')
    return CONDS.index(condition),int(fold[-1]),protocol


def slot_arrays(geometry,cell):
    cond,fold,_=fold_identity(cell)
    return geometry['partitions'][cond,fold],geometry['partitions'][cond,1-fold]


def label_bindings():
    record=read(LABEL/'complete.json')
    result={}
    for protocol,key in PROTOCOLS.items():
        item=record['cohorts'][f'{protocol}-TRAIN']; name=f'{protocol}-TRAIN.npy'
        if (item['scenes'],item['candidates_per_scene'],item['max_singleton_delta'])!=(4096,64,0):
            raise ValueError('Only the original 4,096 row TRAIN64 native label release is admissible')
        if key not in item['metric_names']: raise ValueError('Missing required native scalar')
        result[protocol]={'file':str(LABEL/name),'sha256':record['files_sha256'][name],
                          'columns':len(item['metric_names']),'score_column':item['metric_names'].index(key),'score_name':key}
    return result,record['menu_plan_sha256']


def prepare(args):
    contract=lock_contract(); out=local(args.out)
    bindings,menu_sha=label_bindings(); menu=read(MENU/'complete.json'); known=menu['files_sha256']
    if sha(MENU/'complete.json')!=menu_sha or any(sha(MENU/name)!=known[name] for name in ('TRAIN.npz','BANK.npz')):
        raise ValueError('Original TRAIN menu/physical bank no longer matches original release')
    with np.load(MENU/'TRAIN.npz',allow_pickle=False) as z:
        info={k:z[k] for k in ('candidate_ids','tokens','sessions','logs','pair_id','pair_side')}
    with np.load(MENU/'BANK.npz',allow_pickle=False) as z:
        poses=z['poses']
        if poses.shape!=(256,8,3) or z['interval'].item()!=.5:
            raise ValueError('Unexpected self-built TRAIN motion bank')
    pairs=np.unique(info['pair_id']); original=np.sort(np.random.default_rng(PAIR_SEED).choice(pairs,1024,replace=False))
    if args.smoke_pairs:
        chosen=original[np.linspace(0,len(original)-1,args.smoke_pairs,dtype=int)]
    else:
        chosen=original
    committed=np.flatnonzero(np.isin(info['pair_id'],chosen))
    if len(committed)!=2*len(chosen) or (not args.smoke_pairs and len(set(info['sessions'][committed]))!=130):
        raise ValueError('Original matched panel did not reproduce the 130 recordings and paired design')
    idx=info['candidate_ids'][committed]
    if idx.shape!=(len(committed),64) or idx.min()<0 or idx.max()>=len(poses) or any(len(set(row))!=64 for row in idx):
        raise ValueError('Each scene must have the original, unique TRAIN64 action roster')
    n=len(committed)
    partitions=np.empty((2,2,n,32),np.int16); projection=np.empty((n,64)); ranges=np.empty((n,4))
    directions=np.asarray([np.sqrt(3)/2,.5])
    last=poses[:,7,:2].astype(float); prior=poses[:,6,:2].astype(float)
    score=(last/20+(last-prior)/(.5*8))@directions
    current=info['pair_id'][committed]; membership={}
    for k,row in enumerate(idx):
        pair=int(current[k]); known_ids=set(map(int,row)); prev=membership.setdefault(pair,known_ids)
        if prev!=known_ids: raise ValueError('Pair endpoints do not share the same bank IDs')
        sh=sorted(range(64),key=lambda loc:(stable_hash(pair,SPLIT_SEED,int(row[loc])),int(row[loc])))
        proj=score[row]; projection[k]=proj
        geom=np.lexsort((row,proj)); gp=proj[geom]; ranges[k]=[gp[0],gp[31],gp[32],gp[-1]]
        for cond,sequence in enumerate((sh,geom)):
            for fold in (0,1):
                pool=np.asarray(sequence[32*fold:32*(fold+1)]); partitions[cond,fold,k]=pool[np.argsort(row[pool])]
    for pair in chosen:
        r=np.flatnonzero(current==pair)
        if len(r)!=2 or set(info['pair_side'][committed[r]])!={0,1}:
            raise ValueError('Retain both original relation endpoints')
        for cond in range(2):
            for fold in (0,1):
                if not np.array_equal(idx[r[0],partitions[cond,fold,r[0]]],idx[r[1],partitions[cond,fold,r[1]]]):
                    raise ValueError('Pairwise ID partition not shared exactly')
    data={k:v[committed] for k,v in info.items() if k!='candidate_ids'}
    with stage(out) as work:
        archive(work/'geometry.npz',rows=committed,ids=idx,phi=embed(poses)[idx],partitions=partitions,
                projection=projection,projection_ranges=ranges,**data)
        save(work/'complete.json',{'status':'sealed_geometry_without_any_native_score_read','split':'TRAIN',
              'engineered_subset':bool(args.smoke_pairs),'fields':list(data),'scenes':n,'pairs':len(chosen),
              'recordings':len(set(data['sessions'])),'design_original_pair_seed':PAIR_SEED,'id_shuffle_seed':SPLIT_SEED,
              'geometry_sha256':sha(work/'geometry.npz'),'contract_sha256':contract,'labels_declared_identity':bindings,
              'geometry_input_sha256':{'TRAIN.npz':known['TRAIN.npz'],'BANK.npz':known['BANK.npz'],'menu':menu_sha,
                                       'label_receipt':sha(LABEL/'complete.json')},'created_at_utc':utc()})
    print(f'Frozen geometry for {n} TRAIN scenes and {len(chosen)} intact pairs. No label arrays opened.',flush=True)


def geometry(d):
    base=local(d); receipt=read(base/'complete.json')
    if receipt['status']!='sealed_geometry_without_any_native_score_read' or receipt['contract_sha256']!=lock_contract() or receipt['geometry_sha256']!=sha(base/'geometry.npz'):
        raise ValueError('Geometry or paper contract changed before blind prediction')
    with np.load(base/'geometry.npz',allow_pickle=False) as z: data={k:z[k] for k in z.files}
    return base,receipt,data


def read_label_cells(proof,rows,slots,*,verify_bytes=False):
    path=Path(proof['file'])
    if path.parent!=LABEL or path.name not in ('v1-TRAIN.npy','v2-TRAIN.npy'):
        raise ValueError('Reject all paths except the declared native TRAIN q columns')
    if verify_bytes and sha(path)!=proof['sha256']:
        raise ValueError('Authoritative native TRAIN file bytes changed')
    data=np.load(path,mmap_mode='r',allow_pickle=False)
    if data.shape!=(4096,64,proof['columns']) or data.dtype!=np.float64 or slots.shape!=(len(rows),32):
        raise ValueError('Must gather only a named 32-action split from the native TRAIN file')
    values=data[rows[:,None],slots,proof['score_column']]
    if not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError('Source native reward outside [0,1]')
    return values


def pack_e(args):
    base,receipt,g=geometry(args.geometry); dest=local(args.out)
    e,d=slot_arrays(g,args.cell); _,_,protocol=fold_identity(args.cell); r=np.arange(len(e))[:,None]
    if np.any(np.sort(np.concatenate((e,d),axis=1),axis=1)!=np.arange(64)):
        raise ValueError('E and D must be exhaustive and disjoint every time')
    # One partial advanced index. Do not hash or read the full label matrix before the blind seal.
    q=read_label_cells(receipt['labels_declared_identity'][protocol],g['rows'],e)
    with stage(dest) as work:
        archive(work/'evidence.npz',rows=g['rows'],eid=g['ids'][r,e],did=g['ids'][r,d],ep=g['phi'][r,e],dp=g['phi'][r,d],
                eq=q,pair_id=g['pair_id'])
        save(work/'complete.json',{'status':'E_label_shard_only','cell':args.cell,'scenes':len(q),'label_cells_read':int(q.size),
              'label_files_opened':1,'D_label_cells_read':0,'geometry_receipt_sha256':sha(base/'complete.json'),
              'evidence_sha256':sha(work/'evidence.npz'),'created_at_utc':utc()})


def predict_cell(args):
    start=monotonic(); src=local(args.evidence); out=local(args.out)
    receipt=read(src/'complete.json'); cell=receipt['cell']; fold_identity(cell)
    if receipt['status']!='E_label_shard_only' or receipt['D_label_cells_read']!=0 or receipt['evidence_sha256']!=sha(src/'evidence.npz'):
        raise ValueError('Blind predictor accepts only one intact E-label file')
    with np.load(src/'evidence.npz',allow_pickle=False) as z:
        if set(z.files)!={'rows','eid','did','ep','dp','eq','pair_id'}:
            raise ValueError('Prediction payload exposed an unregistered field')
        a={k:z[k] for k in z.files}
    n=len(a['rows']); m=len(METHODS)
    losses=np.empty((n,m,32)); ties=np.empty((n,m,32),bool); picks=np.empty((n,m),np.int16)
    bits=np.empty((n,2,32,BITS),np.uint8); edge_idx=[0]; origins=[]; destinations=[]; directions=[]; null_dirs=[]; removed=[]
    cond,fold,protocol=cell.split('-'); fold=int(fold[-1]); pairs=a['pair_id']
    for s in range(n):
        if set(a['eid'][s])&set(a['did'][s]) or not np.all(np.diff(a['eid'][s])>0) or not np.all(np.diff(a['did'][s])>0):
            raise ValueError('Endpoint separation and deterministic ID order were lost')
        salt=stable_hash(int(pairs[s]),cond,fold,protocol,SHUFFLE_SEED)
        rng=np.random.default_rng(int.from_bytes(salt[:8],'big'))
        loss,bit,i,j,sign,null,drop=predict(a['ep'][s],a['dp'][s],a['eq'][s],rng)
        losses[s]=loss;bits[s]=bit
        eligible=loss<=loss.min(axis=1,keepdims=True)+TIE
        ties[s]=eligible;picks[s]=eligible.argmax(1)  # all D IDs already ordered, independent of rewards
        picks[s,-1]=min(range(32),key=lambda j:(stable_hash(int(pairs[s]),cond,fold,RANDOM_SEED,int(a['did'][s,j])),int(a['did'][s,j])))
        origins.extend(a['eid'][s,i]); destinations.extend(a['eid'][s,j]); directions.extend(sign); null_dirs.extend(null)
        removed.append(drop);edge_idx.append(len(origins))
    if not np.take_along_axis(ties,picks[:,:,None],axis=2).all(): raise ValueError('Chosen command outside its blind tie set')
    with stage(out) as work:
        archive(work/'blind.npz',rows=a['rows'],eid=a['eid'],did=a['did'],losses=losses,ties=ties,selected=picks,satisfaction=bits,
                edge_offsets=np.asarray(edge_idx),edge_A=np.asarray(origins,np.int16),edge_B=np.asarray(destinations,np.int16),
                edge_sign=np.asarray(directions,np.int8),edge_sign_null=np.asarray(null_dirs,np.int8),
                degenerate_edges_removed=np.asarray(removed,np.int16),methods=METHODS)
        save(work/'complete.json',{'status':'blind_prediction_sealed','cell':cell,'scenes':n,'D_commands':n*32,
              'methods':list(METHODS),'evidence_receipt_sha256':sha(src/'complete.json'),'blind_sha256':sha(work/'blind.npz'),
              'predictor_source_sha256':sha(Path(__file__)),'math_source_sha256':sha(TASK/'src/heldout_action_math.py'),
              'D_label_cells_read_by_predictor':0,'native_score_arrays_opened_by_predictor':0,'worker_s':monotonic()-start,
              'sealed_at_utc':utc()})


def orchestrate(args):
    start=monotonic(); src,receipt,_=geometry(args.geometry); dest=local(args.out)
    if not 1<=args.workers<=min(len(CELLS),len(os.sched_getaffinity(0))):
        raise ValueError('Use 1–8 workers with one process per blind condition/fold/protocol')
    cli=[sys.executable,'-B',str(Path(__file__))]
    with stage(dest) as out:
        def cell_job(cell):
            parent=out/cell;parent.mkdir()
            proof=parent/'evidence'; result=parent/'prediction'
            subprocess.run([*cli,'pack-e','--geometry',str(src),'--cell',cell,'--out',str(proof)],cwd=TASK,check=True)
            subprocess.run([*cli,'predict-cell','--evidence',str(proof),'--out',str(result)],cwd=TASK,check=True)
            return cell,{'evidence_receipt_sha256':sha(proof/'complete.json'),'prediction_receipt_sha256':sha(result/'complete.json')}
        with ThreadPoolExecutor(args.workers) as pool: received=dict(pool.map(cell_job,CELLS))
        save(out/'complete.json',{'status':'ALL_BLIND_D_PROFILES_SEALED_BEFORE_REVEAL','split':'TRAIN','cells':received,
              'geometry_receipt_sha256':sha(src/'complete.json'),'contract_sha256':receipt['contract_sha256'],
              'scenes':receipt['scenes'],'prediction_methods':list(METHODS),'process_isolation':'separate process per data shard and blind predictor',
              'wall_s':monotonic()-start,'sealed_at_utc':utc()})
    print(f'Sealed {len(CELLS)} independent E-only prediction decks before any D labels were unsealed.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); cmd=parser.add_subparsers(dest='mode',required=True)
    a=cmd.add_parser('prepare');a.add_argument('--out',required=True,type=Path);a.add_argument('--smoke-pairs',choices=(1,2,3,4),type=int)
    for name in ('predict','pack-e'):
        b=cmd.add_parser(name);b.add_argument('--geometry',required=True,type=Path);b.add_argument('--out',required=True,type=Path)
        if name=='predict': b.add_argument('--workers',type=int,default=8)
        else:b.add_argument('--cell',choices=CELLS,required=True)
    c=cmd.add_parser('predict-cell');c.add_argument('--evidence',required=True,type=Path);c.add_argument('--out',required=True,type=Path)
    val=parser.parse_args(); {'prepare':prepare,'predict':orchestrate,'pack-e':pack_e,'predict-cell':predict_cell}[val.mode](val)


if __name__=='__main__':
    main()
