"""Export native top-one DrivoR trajectories into immutable TRAIN-only shards."""
import argparse
import errno
from functools import lru_cache
from pathlib import Path
import pickle
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

from public_planner_teacher import (BACKBONE, BACKBONE_SHA, CONFIG, CORPUS, PLAN,
                                    RELEASES, ROOT, UPSTREAM, UPSTREAM_COMMIT, WEIGHTS,
                                    WFIELDS, identity, observed_inputs, package_runtime, read, sha,
                                    smoke_cases, stamp, write)


def dataset():
    plan=read(PLAN/'plan.json')
    if plan['split']!='TRAIN' or plan['count']!=85813 or sum(x['count'] for x in plan['chunks'])!=85813:
        raise ValueError('Only the complete registered 85,813 scene project TRAIN source is supported')
    indices=np.load(CORPUS/'TRAIN/index.npy',allow_pickle=False)
    tokens=np.load(CORPUS/'TRAIN/token.npy',allow_pickle=False).astype(str)
    membership=dict(zip(indices.tolist(),tokens.tolist(),strict=True))
    if len(membership)!=plan['count'] or len(set(membership.values()))!=plan['count']:
        raise ValueError('TRAIN identity is incomplete or duplicated')
    return plan,membership


def load_rows(item,membership):
    path=PLAN/f"{item['name']}.json"
    if sha(path)!=item['sha256']:
        raise ValueError(f'Changed frozen TRAIN manifest {path}')
    rows=read(path)
    if len(rows)!=item['count'] or any(membership.get(r['index'])!=r['token'] for r in rows):
        raise ValueError(f'Unexpected token membership for {path}')
    return rows


def load_native(version,device,initialization_time):
    from omegaconf import OmegaConf
    import inspect
    import torch
    from navsim.agents.drivoR.drivor_agent import DrivoRAgent
    from navsim.common.dataclasses import AgentInput
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    if not Path(inspect.getfile(DrivoRAgent)).is_relative_to(UPSTREAM) or sha(BACKBONE)!=BACKBONE_SHA:
        raise ValueError('Unexpected official model source or DINOv2 initialization identity')
    release=RELEASES[version]
    path=ROOT/release[0]
    proof=identity(path,release)
    if torch.serialization.get_unsafe_globals_in_checkpoint(path):
        raise ValueError('Weights-only checkpoint rejected')
    config=CONFIG/'common/agent/drivoR.yaml'
    cfg=OmegaConf.load(config).config
    cfg.image_backbone.model_weights=str(BACKBONE)
    cfg.update(dict(zip(WFIELDS,WEIGHTS[version],strict=True)))
    agent=DrivoRAgent(config=cfg,lr_args={},checkpoint_path=str(path),progress_bar=False)
    agent.initialize()
    agent=agent.eval().to(device)
    return {'agent':agent,'input':AgentInput,'sensor':agent.get_sensor_config(),
            'native_predictor':AgentLightningModule(agent=agent,for_viz=False).eval(),
            'identity':{'version':version,'checkpoint_sha256':proof['sha256'],'config_sha256':sha(config),
                        'author_code_sha256':sha(Path(inspect.getfile(DrivoRAgent))),
                        'author_predict_source_sha256':sha(Path(inspect.getfile(AgentLightningModule))),
                        'upstream_commit':UPSTREAM_COMMIT,'backbone_sha256':BACKBONE_SHA,
                        'adapter_source_sha256':sha(Path(__file__)),
                        'strict_native_initialize':True,'device':torch.cuda.get_device_name(0) if device=='cuda' else 'cpu',
                        'torch':torch.__version__,'initialization_s':monotonic()-initialization_time}}


@lru_cache(maxsize=1)
def cached_frames(path):
    with path.open('rb') as f:
        return pickle.load(f)


def one(row,model,device):
    import torch
    frames=cached_frames(Path(row['raw_path']))
    agent_input,images,history=observed_inputs(row,model['sensor'],model['input'],frames=frames,image_hashes=False)
    features={}
    for builder in model['agent'].get_feature_builders():
        features.update(builder.compute_features(agent_input))
    if features['image'].shape!=(4,3,672,1148) or features['ego_status'].shape!=(4,11):
        raise ValueError('Unexpected native camera or history shape')
    features={k:x[None].to(device) for k,x in features.items()}
    with torch.inference_mode():
        result=model['native_predictor'].predict_step((features,{},[row['token']]),0)
    poses=result[row['token']]['trajectory'].poses
    if poses.shape!=(8,3) or not np.isfinite(poses).all():
        raise ValueError(f'Invalid official trajectory {row["token"]}')
    return poses.astype(np.float32,copy=False)


def output_root(p):
    out=p.resolve()
    if not out.is_relative_to(ROOT) or out==ROOT:
        raise ValueError('Output must be a specific directory in public_planner_teacher runtime')
    return out


def verify_part(out,item,rows,version,audit_sha):
    p=out/item['name']
    r=read(p/'complete.json')
    if (r['status']!='NATIVE_TEACHER_TRAIN_SHARD' or r['split']!='TRAIN' or r['rows']!=item['count']
            or r['project_tune_independence'] is not False or r['audit_sha256']!=audit_sha
            or r['source_train_chunk_sha256']!=item['sha256'] or r['native_runtime']['version']!=version
            or r['native_runtime']['checkpoint_sha256']!=RELEASES[version][2]
            or r['predictions_sha256']!=sha(p/'plans.npz')):
        raise ValueError(f'Incomplete or changed teacher shard {p}')
    with np.load(p/'plans.npz',allow_pickle=False) as z:
        if (z['token'].tolist()!=[x['token'] for x in rows]
                or z['index'].tolist()!=[x['index'] for x in rows]
                or z['plan'].shape!=(len(rows),8,3) or z['plan'].dtype!=np.float32
                or not np.isfinite(z['plan']).all()):
            raise ValueError(f'Invalid native teacher plans {p}')
    return r


def verify_audit(path):
    record=read(path)
    if (record['status']!='BLOCK_CURRENT_PROJECT_TUNE' or record['upstream_source_commit']!=UPSTREAM_COMMIT
            or any(record['release_assets'][v]['sha256']!=m[2] for v,m in RELEASES.items())):
        raise ValueError('The published release and adverse project split audit must be bound to every artifact')
    return sha(path)


def worker(args):
    import shutil
    start=monotonic()
    package_runtime()
    import torch
    torch.set_num_threads(4 if args.device=='cpu' else 1)
    torch.backends.cuda.matmul.allow_tf32=False
    if np.__version__.split('.')[0]=='1':
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    out=output_root(args.out); out.mkdir(parents=True,exist_ok=True)
    proof_sha=verify_audit(args.audit)
    plan,membership=dataset()
    chunks=plan['chunks']
    lo,hi=(i*len(chunks)//args.world_size for i in (args.rank,args.rank+1))
    model=None
    for item in chunks[lo:hi]:
        rows=load_rows(item,membership)
        dest=out/item['name']
        if dest.exists():
            verify_part(out,item,rows,args.version,proof_sha)
            continue
        if model is None:
            model=load_native(args.version,args.device,start)
        begin=monotonic()
        temp=out/f'.{item["name"]}-{uuid4().hex}'
        temp.mkdir(exist_ok=False)
        try:
            plans=np.stack([one(row,model,args.device) for row in rows])
            np.savez(temp/'plans.npz',token=np.asarray([r['token'] for r in rows]),
                     index=np.asarray([r['index'] for r in rows]),plan=plans)
            write(temp/'complete.json',{'status':'NATIVE_TEACHER_TRAIN_SHARD','split':'TRAIN',
                  'project_tune_independence':False,'audit_sha256':proof_sha,
                  'source_train_chunk_sha256':item['sha256'],'source_full_train_plan_sha256':sha(PLAN/'plan.json'),
                  'native_runtime':model['identity'],'rows':len(rows),'predictions_sha256':sha(temp/'plans.npz'),
                  'wall_s':monotonic()-begin,'created_utc':stamp()})
            try:
                temp.rename(dest)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST,errno.ENOTEMPTY):
                    raise
                verify_part(out,item,rows,args.version,proof_sha)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        print(f'{args.version} TRAIN {item["name"]} {len(rows)} trajectories in {monotonic()-begin:.2f}s',flush=True)


def smoke_check(args):
    package_runtime()
    import torch
    torch.set_num_threads(4 if args.device=='cpu' else 1)
    torch.backends.cuda.matmul.allow_tf32=False
    if np.__version__.split('.')[0]=='1':
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    proof_sha=verify_audit(args.audit)
    ref=read(args.reference)
    if ref['audit_receipt_sha256']!=proof_sha:
        raise ValueError('Smoke source and release audit differ')
    cases,_=smoke_cases(ref['runs'][args.version]['scenes'])
    model=load_native(args.version,args.device,monotonic())
    delays=[]; deltas=[]
    for row in cases:
        start=monotonic()
        result=one(row,model,args.device)
        delays.append(monotonic()-start)
        old=np.asarray(ref['runs'][args.version]['upstream_trajectories'][row['token']],dtype=np.float32)
        delta=float(np.max(np.abs(result-old)))
        if delta>1e-6:
            raise ValueError(f'Production writer changed the official trajectory for {row["token"]}: {delta}')
        deltas.append(delta)
    write(args.out,{'status':'PRODUCTION_PATH_MATCHES_NATIVE_ON_TINY_TRAIN_SET','split':'TRAIN','count':len(cases),
          'project_tune_independence':False,'reference_sha256':sha(args.reference),'audit_sha256':proof_sha,
          'native_runtime':model['identity'],'max_abs_difference':max(deltas),
          'cold_scene_and_warm_p50_seconds':[delays[0],float(np.median(delays[1:]))],
          'single_scene_seconds':delays,'warm_p90_seconds':float(np.quantile(delays[1:],.9)),'created_utc':stamp()})


def finalize(args):
    out=output_root(args.out)
    proof_sha=verify_audit(args.audit)
    plan,membership=dataset()
    total, seen, refs = 0,set(),{}
    for item in plan['chunks']:
        rows=load_rows(item,membership)
        tokens={r['token'] for r in rows}
        if seen&tokens:
            raise ValueError('Unexpected duplicate across completed export shards')
        seen|=tokens
        r=verify_part(out,item,rows,args.version,proof_sha)
        total+=r['rows'];refs[item['name']]=sha(out/item['name']/'complete.json')
    if total!=85813 or seen!=set(membership.values()):
        raise ValueError('Full TRAIN coverage must be exact')
    write(out/'complete.json',{'status':'EXACT_FULL_TRAIN_EXPORT','split':'TRAIN','project_tune_independence':False,
          'teacher_version':args.version,'checkpoint_sha256':RELEASES[args.version][2],'audit_sha256':proof_sha,
          'source_train_plan_sha256':sha(PLAN/'plan.json'),'rows':total,'shard_receipts_sha256':refs,'created_utc':stamp()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='operation',required=True)
    for name in ('smoke-check','worker','finalize'):
        p=sub.add_parser(name)
        p.add_argument('--out',type=Path,required=True)
        p.add_argument('--audit',type=Path,required=True)
        p.add_argument('--version',choices=tuple(RELEASES),required=True)
        if name in ('worker','smoke-check'):
            p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
        if name=='worker':
            p.add_argument('--rank',type=int,default=0)
            p.add_argument('--world-size',type=int,default=1)
            p.add_argument('--full-train',action='store_true',required=True)
        if name=='smoke-check':
            p.add_argument('--reference',type=Path,required=True)
    args=ap.parse_args()
    if args.operation=='worker' and not 0<=args.rank<args.world_size<=128:
        ap.error('Require 0 <= rank < world-size <= 128')
    {'smoke-check':smoke_check,'worker':worker,'finalize':finalize}[args.operation](args)


if __name__=='__main__':
    main()
