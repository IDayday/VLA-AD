"""Freeze the TRAIN512 teacher availability panel and export its actual native commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

from public_planner_teacher import (CORPUS, PLAN, ROOT, TASK, observed_inputs, package_runtime,
                                    read, sha, smoke_cases, stamp, write)
from public_planner_teacher_export import cached_frames, load_native, verify_audit

DATA=CORPUS/'TRAIN'
BRANCH=ROOT/'value'
CONTRACT=TASK/'research/public-planner-teacher-value-contract.md'
LOCK=TASK/'records/public-planner-teacher-value-contract-lock.json'
PANEL=BRANCH/'panel512.json'
STUDENT=TASK/'weights/frozen-primary-v1/primary-s2.pt'
STUDENT_SHA='0aa2de96bbcbe648d2d94cae8bf43e6c5dadb06fcb49db59e54098f043849fde'
AUDIT=TASK/'records/public-planner-teacher-audit.json'
ORIGINAL=TASK/'records/public-planner-teacher-dsw-v2.json'
SHARE_GATE=TASK/'records/public-planner-teacher-value-share-gate.json'
N=512
SEED=270910
MODELS=('teacher_v1','teacher_v2','primary_s2','log_expert')
IDENTITY=('token','session','log','frame','index')


def key(*parts):
    from hashlib import sha256
    return sha256('|'.join(map(str,(SEED,*parts))).encode('utf-8')).digest()


def lock():
    d=read(LOCK)
    if d['status']!='frozen_before_sampling_inference_or_scoring' or d['sha256']!=sha(CONTRACT):
        raise ValueError('Changed teacher comparison contract')
    return d['sha256']


def freeze():
    contract=lock()
    plan_path=PLAN/'plan.json'
    plan=read(plan_path)
    if plan['split']!='TRAIN' or plan['count']!=85813 or not read(DATA/'complete.json')['is_full']:
        raise ValueError('Expected exact, frozen original TRAIN')
    if read(DATA/'complete.json')['plan_sha256']!=sha(plan_path):
        raise ValueError('Raw (z,mask,aux) and TRAIN case rows must originate from the same plan')
    arrays={k:np.load(DATA/f'{k}.npy',allow_pickle=False) for k in IDENTITY}
    tokens=arrays['token'].astype(str)
    sessions=arrays['session'].astype(str)
    sessions_order=sorted(set(sessions),key=lambda s:(key('recording_quota',s),s))
    if len(sessions_order)!=130 or len(set(tokens))!=85813:
        raise ValueError('Frozen scene/recording identity changed')
    quotas={s:(4 if i<122 else 3) for i,s in enumerate(sessions_order)}
    selected=[]
    for recording,count in sorted(quotas.items()):
        pool=np.flatnonzero(sessions==recording)
        picked=sorted(pool,key=lambda idx:(key('scene',recording,tokens[idx]),tokens[idx]))[:count]
        if len(picked)!=count:
            raise ValueError('A recording lacks enough fixed TRAIN scenes')
        selected.extend(picked)
    rows={}
    chosen={tokens[i]:int(i) for i in selected}
    for block in plan['chunks']:
        path=PLAN/(block['name']+'.json')
        if sha(path)!=block['sha256']:
            raise ValueError('Frozen TRAIN source chunk changed')
        for row in read(path):
            token=row['token']
            if token not in chosen:
                continue
            idx=chosen[token]
            if (row['session']!=sessions[idx] or row['log_name']!=str(arrays['log'][idx])
                    or row['frame_index']!=int(arrays['frame'][idx]) or row['index']!=int(arrays['index'][idx])
                    or token in rows):
                raise ValueError('Frozen student and teacher source refer to different physical anchors')
            rows[token]={**row,'corpus_row':idx,'source_chunk_sha256':block['sha256']}
    if len(rows)!=N or len(selected)!=N:
        raise ValueError('Registered panel is incomplete')
    ordered=[rows[tokens[idx]] for idx in selected]
    write(PANEL,{'status':'FROZEN_BEFORE_PLANS_OR_SCORES','split':'TRAIN','size':N,'recordings':130,
          'contract_sha256':contract,'seed':SEED,'recording_quotas':quotas,'sample':ordered,
          'source_train_plan_sha256':sha(plan_path),'identity_sha256':{f:sha(DATA/(f+'.npy')) for f in IDENTITY},
          'student_sha256':STUDENT_SHA,'created_utc':stamp()})
    print(f'Frozen {N} TRAIN scenes in 130 recordings, SHA {sha(PANEL)}',flush=True)


def panel(smoke):
    p=read(PANEL)
    if (p['status']!='FROZEN_BEFORE_PLANS_OR_SCORES' or p['split']!='TRAIN'
            or (p['size'],p['recordings'],p['seed'])!=(N,130,SEED)
            or p['source_train_plan_sha256']!=sha(PLAN/'plan.json')
            or p['contract_sha256']!=lock() or p['student_sha256']!=STUDENT_SHA
            or len(p['sample'])!=N or len({r['token'] for r in p['sample']})!=N):
        raise ValueError('The fixed TRAIN panel no longer matches its receipt')
    return [p['sample'][j] for j in np.linspace(0,N-1,6,dtype=int)] if smoke else p['sample']


def setup():
    package_runtime()
    import torch
    torch.set_num_threads(1)
    if np.__version__.split('.')[0]=='1':
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    return torch


def preprocessing(model):
    builders=model['agent'].get_feature_builders()
    if len(builders)!=1:
        raise ValueError('Expected exactly one shared vanilla DrivoR feature builder')
    from omegaconf import OmegaConf
    cfg=OmegaConf.to_container(builders[0]._config,resolve=True)
    # These differ only in the model's final native score combination.
    for k in ('noc','dac','ddc','ttc','ep','comfort'):
        cfg.pop(k)
    return builders[0],cfg


def teachers(device):
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    versions={v:load_native(v,device,monotonic()) for v in ('v1','v2')}
    left,right=[preprocessing(v) for v in versions.values()]
    if left[1]!=right[1] or list(versions['v1']['sensor'].__dict__.items())!=list(versions['v2']['sensor'].__dict__.items()):
        raise ValueError('Released versions have different preprocessing or sensor contracts')
    return versions,left[0]


def teacher_pair(row,models,builder,device,aux=None):
    import torch
    prep=models['v1']
    source=cached_frames(Path(row['raw_path']))
    ai, _, _=observed_inputs(row,prep['sensor'],prep['input'],frames=source,image_hashes=False)
    features=builder.compute_features(ai)
    if features['image'].shape!=(4,3,672,1148) or features['ego_status'].shape!=(4,11):
        raise ValueError('Teacher camera/state size changed')
    error = None
    if aux is not None:
        ego=features['ego_status'].numpy()
        # Original student aux layout stores four local SE2 states, the current command and dynamics,
        # then a repeated current command. The teacher consumes the same past states and anchor.
        want=np.concatenate((ego[:,:3].ravel(),ego[-1,7:],ego[-1,3:7],ego[-1,7:]))
        error=float(np.max(np.abs(want-aux)))
        if error>1e-5:
            raise ValueError(f'Anchor ego state mismatch for {row["token"]}: {error}')
    features={k:x[None].to(device) for k,x in features.items()}
    outputs=[]
    with torch.inference_mode():
        for v in ('v1','v2'):
            pred=models[v]['native_predictor'].predict_step((features,{},[row['token']]),0)
            p=pred[row['token']]['trajectory'].poses.astype(np.float32,copy=False)
            if p.shape!=(8,3) or not np.isfinite(p).all():
                raise ValueError(f'Invalid official teacher plan {row["token"]}')
            outputs.append(p)
    return outputs,error


def share_gate(args):
    setup()
    original=read(ORIGINAL)
    if (original.get('audit_receipt_sha256')!=verify_audit(AUDIT)
            or original['status']!='TECHNICAL_TRAIN_ONLY_NOT_ADMISSIBLE_FOR_CURRENT_TUNE'):
        raise ValueError('Trusted original singleton reference changed')
    models,builder=teachers(args.device)
    cases,_=smoke_cases(6)
    deltas={}
    for row in cases:
        outputs,_=teacher_pair(row,models,builder,args.device)
        t=row['token']
        deltas[t]={v:float(np.max(np.abs(out-np.asarray(original['runs'][v]['upstream_trajectories'][t],np.float32))))
                   for v,out in zip(('v1','v2'),outputs,strict=True)}
    worst=max(max(x.values()) for x in deltas.values())
    passed=worst<=1e-6
    write(SHARE_GATE,{'status':'SHARED_INPUT_VERIFIED' if passed else 'SHARED_INPUT_REJECTED',
          'split':'TRAIN','scenes':len(cases),'source_sha256':sha(Path(__file__)),
          'reference_sha256':sha(ORIGINAL),'max_abs_difference':worst,'pose_delta_by_token':deltas,
          'teacher_models':{v:d['identity'] for v,d in models.items()},'created_utc':stamp()})
    if not passed:
        raise ValueError(f'Teacher shared preprocessing differed from original {worst}')
    print(f'Teacher shared RGB decode max absolute difference {worst}',flush=True)


def require_teacher_gate():
    r=read(SHARE_GATE)
    if (r['status']!='SHARED_INPUT_VERIFIED' or r['split']!='TRAIN' or r['scenes']!=6
            or r['source_sha256']!=sha(Path(__file__)) or r['reference_sha256']!=sha(ORIGINAL)
            or r['max_abs_difference']>1e-6):
        raise ValueError('No current shared teacher preprocessing equivalence receipt')
    return sha(SHARE_GATE)


def student_plans(rows,device):
    import torch
    from infer_policies import load_policy
    if sha(STUDENT)!=STUDENT_SHA:
        raise ValueError('Primary-s2 changed after freezing')
    network,width=load_policy(STUDENT,device)
    idx=[r['corpus_row'] for r in rows]
    expected={'z':(64,1536),'mask':(64,), 'aux':(24,)}
    arrays={}
    for k,shape in expected.items():
        a=np.load(DATA/(k+'.npy'),mmap_mode='r',allow_pickle=False)
        if a.shape!=(85813,*shape):
            raise ValueError(f'Unexpected raw student array {k}')
        arrays[k]=np.asarray(a[idx]).copy()
    if width!=1536 or arrays['z'].dtype!=np.uint16:
        raise ValueError('Incorrect student checkpoint or BFloat16 source encoding')
    z=torch.from_numpy(arrays['z']).view(torch.bfloat16).float().to(device)
    mask=torch.from_numpy(arrays['mask']).to(device)
    aux=torch.from_numpy(arrays['aux']).to(device)
    torch.set_float32_matmul_precision('high')
    with torch.inference_mode(), torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
        plan=network(z,mask,aux).float().cpu().numpy()
    return plan,arrays['aux']


def outdir(p):
    out=p.resolve()
    if not out.is_relative_to(BRANCH) or out==BRANCH:
        raise ValueError('Choose a unique output below value experiment runtime')
    return out


def arr_write(path,**arrays):
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_name(f'.{path.name}-{uuid4().hex}')
    with tmp.open('xb') as f:
        np.savez_compressed(f,**arrays)
    os.link(tmp,path)
    tmp.unlink()


def worker(args):
    torch=setup()
    gate=require_teacher_gate()
    samples=panel(args.smoke)
    rows=list(np.array_split(np.asarray(samples,dtype=object),args.devices)[args.rank])
    out=outdir(args.out)
    file=out/'lanes'/f'{args.rank:02d}.npz'
    if file.exists():
        raise FileExistsError(file)
    start=monotonic()
    student,aux=student_plans(rows,args.device)
    models,builder=teachers(args.device)
    expert=np.load(DATA/'gt.npy',mmap_mode='r',allow_pickle=False)
    result=[]; errors=[]
    for i,row in enumerate(rows):
        tracks,error=teacher_pair(row,models,builder,args.device,aux[i])
        result.append(np.stack([*tracks,student[i],expert[row['corpus_row']]]))
        errors.append(error)
    poses=np.asarray(result,dtype=np.float32)
    if poses.shape!=(len(rows),len(MODELS),8,3) or not np.isfinite(poses).all():
        raise ValueError('Invalid registered plans')
    arr_write(file,tokens=[r['token'] for r in rows],poses=poses)
    write(file.with_suffix('.json'),{'split':'TRAIN','reference_gate_sha256':gate,'panel_sha256':sha(PANEL),
          'student_source_sha256':sha(TASK/'src/infer_policies.py'),'student_checkpoint_sha256':STUDENT_SHA,
          'teacher_models':{v:d['identity'] for v,d in models.items()},'score_source_sha256':sha(TASK/'src/score_candidates.py'),
          'predictions_sha256':sha(file),'n':len(rows),'max_student_teacher_input_state_delta':max(errors),
          'device':torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu','worker_seconds':monotonic()-start})


def launch(args):
    start=monotonic()
    gate=require_teacher_gate()
    rows=panel(args.smoke)
    if (args.smoke and args.devices!=1) or (not args.smoke and (args.device,args.devices)!=('cuda',16)):
        raise ValueError('Use DSW single-device smoke or the full sixteen-device DLC panel')
    out=outdir(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/'lanes').mkdir()
    (out/'logs').mkdir()
    roster=os.getenv('CUDA_VISIBLE_DEVICES','').split(',')
    if roster==['']:
        roster=list(map(str,range(args.devices)))
    if len(roster)!=args.devices or len(set(roster))!=args.devices:
        raise ValueError('Device visibility must match the actual declared lanes')
    def pump(rank):
        cmd=[sys.executable,'-B',str(Path(__file__)),'worker','--out',str(out),'--device',args.device,
             '--rank',str(rank),'--devices',str(args.devices)]
        if args.smoke:
            cmd.append('--smoke')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=roster[rank],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (out/'logs'/f'{rank:02d}.log').open('x') as f:
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=args.devices) as ex:
        list(ex.map(pump,range(args.devices)))
    tokens=[]; poses=[]; bindings={}
    for rank in range(args.devices):
        file=out/'lanes'/f'{rank:02d}.npz'
        rec=read(file.with_suffix('.json'))
        if (rec['predictions_sha256']!=sha(file) or rec['split']!='TRAIN' or rec['reference_gate_sha256']!=gate
                or rec['panel_sha256']!=sha(PANEL) or rec['student_checkpoint_sha256']!=STUDENT_SHA):
            raise ValueError(f'Tampered prediction lane {rank}')
        bindings[file.with_suffix('.json').name]=sha(file.with_suffix('.json'))
        with np.load(file,allow_pickle=False) as shard:
            tokens.extend(shard['tokens'].tolist())
            poses.extend(shard['poses'])
    if tokens!=[r['token'] for r in rows] or np.asarray(poses).shape!=(len(rows),len(MODELS),8,3):
        raise ValueError('A frozen row is missing, out of order or repeated')
    result=out/'candidates.npz'
    arr_write(result,tokens=tokens,candidate_ids=np.tile(MODELS,(len(rows),1)),poses=np.asarray(poses))
    write(out/'complete.json',{'status':'TRAIN_PLANS_TECHNICAL_SMOKE' if args.smoke else 'FROZEN_TRAIN512_PLANS_COMPLETE',
          'split':'TRAIN','rows':len(rows),'models':MODELS,'panel_sha256':sha(PANEL),'contract_sha256':lock(),
          'shared_gate_sha256':gate,'plans_sha256':sha(result),'lanes':bindings,'devices':args.devices,
          'elapsed_seconds':monotonic()-start,'created_utc':stamp()})
    print(f'Sealed {len(rows)} paired TRAIN plans for {len(MODELS)} commands',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='command',required=True)
    subs.add_parser('freeze')
    for mode in ('share-gate','worker','launch'):
        q=subs.add_parser(mode)
        q.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        if mode!='share-gate':
            q.add_argument('--out',type=Path,required=True)
            q.add_argument('--devices',type=int,default=16)
            q.add_argument('--smoke',action='store_true')
        if mode=='worker':
            q.add_argument('--rank',type=int,required=True)
    a=p.parse_args()
    if a.command=='freeze':
        freeze()
    else:
        {'share-gate':share_gate,'worker':worker,'launch':launch}[a.command](a)


if __name__=='__main__':
    main()
