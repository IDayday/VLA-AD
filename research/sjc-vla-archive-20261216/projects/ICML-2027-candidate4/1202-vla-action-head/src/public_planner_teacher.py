"""Audit the author splits and exercise native DrivoR solely on a tiny project TRAIN panel."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK/'runtime/public_planner_teacher'
UPSTREAM = ROOT/'upstream-f026654'
UPSTREAM_COMMIT = 'f02665403df799c1b4ddd8b0d34e073f0555c13a'
CORPUS = TASK/'runtime/corpus-raw'
PLAN = TASK/'runtime/raw_vlm_causal_v1/TRAIN'
TEAM_DRIVOR = Path('/mnt/yehr_workspace/DrivoR')
COPIES = (TEAM_DRIVOR/'model_weight/drivor_Nav1_25epochs.pth',
          Path('/mnt/zhangt_workspace/ddp_drs_assets/drivor/drivor_Nav1_25epochs.pth'))
LOCAL_EXPORT = TEAM_DRIVOR/'navsim/exp/drivor_navtrain_proposals64'
AMBIGUOUS = ('drivor_Nav1_25epochs.pth',305523131,'e1a678f201e4f1ab93d117caad42782cd7ead293bdced2b5f80212bc92426ae3',337937452)
RELEASES = {
    'v1': ('drivor_Nav1_train_only_85k_25epochs.ckpt',305525829,'0c4d66b0022826972571ab5c7519c6b1b6f49d3257accd7f66bb119d14b3f89d',341420018),
    'v2': ('drivor_Nav2_10epochs.pth',305522875,'6d909158ce4dbb3baf80775c9925b271868915ee9dcec6946c0dd9e57ebddc66',337937539),
}
BACKBONE = TEAM_DRIVOR/'weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors'
BACKBONE_SHA = 'dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d'
CAMS = ('cam_f0','cam_b0','cam_l0','cam_r0')
WFIELDS = ('noc','dac','ddc','ttc','ep','comfort')
WEIGHTS = {'v1':(1.,1.,0.,5.,5.,2.),'v2':(10.,13.,6.,14.,15.,2.)}
RELEASE = 'https://github.com/valeoai/DrivoR/releases/tag/model_weights'
STATE = ('ego2global_translation','ego2global_rotation','ego_dynamic_state','driving_command')
CONFIG = UPSTREAM/'navsim/planning/script/config'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    p = Path(path).resolve()
    if (not p.is_relative_to(TASK) or p.name.split('.')[0] == '.'
            or not any(p.is_relative_to(TASK/top) for top in ('runtime/public_planner_teacher','records'))):
        raise ValueError('Keep the receipt and trajectories in this task')
    if p.exists():
        raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    q = p.with_name(f'.{p.name}.{uuid4().hex}')
    with q.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    os.link(q,p)
    q.unlink()


def package_runtime():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
                      OPENSCENE_DATA_ROOT='/mnt/data/navsim',NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',
                      NUPLAN_MAP_VERSION='nuplan-maps-v1.0',NAVSIM_DEVKIT_ROOT=str(UPSTREAM),
                      NAVSIM_EXP_ROOT=str(ROOT))
    for key in ('TMPDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR'):
        p=ROOT/'cache'/key.lower()
        p.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(p)
    sys.dont_write_bytecode=True
    sys.path[:0] = [
        str(UPSTREAM),str(TEAM_DRIVOR/'nuplan-devkit'),
        '/mnt/workspace/Alpamayo/1121-first-baselines/work/navsim/deps',
        '/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps',
    ]


def identity(path, release):
    fname, n, digest, number = release
    if path.stat().st_size!=n or sha(path)!=digest:
        raise ValueError(f'File does not match immutable release bytes: {path}')
    return {'path':str(path),'bytes':n,'sha256':digest,'release_asset_id':number,
            'filename':fname,'release':RELEASE}


def inspect_weight(path):
    import torch
    if torch.serialization.get_unsafe_globals_in_checkpoint(path):
        raise ValueError('Expected a tensor-only safe checkpoint')
    model=torch.load(path,map_location='cpu',weights_only=True)
    loop=model['loops']['fit_loop']['epoch_loop.batch_progress']
    return {'lightning_epoch':model['epoch'],'optimizer_steps':model['global_step'],
            'batches_in_recorded_epoch':loop['current']['completed'],'last_batch':loop['is_last_batch'],
            'state_dict_tensors':len(model['state_dict']),'pytorch_lightning_version':model['pytorch-lightning_version']}


def restore_split():
    import yaml
    native = CONFIG/'common/train_test_split/scene_filter/navtrain.yaml'
    log_split = CONFIG/'training/default_train_val_test_log_split.yaml'
    records = yaml.load(log_split.read_bytes(),Loader=yaml.CSafeLoader)
    nav = yaml.load(native.read_bytes(),Loader=yaml.CSafeLoader)
    tokens = nav['tokens']
    if len(set(tokens))!=103288 or len(nav['log_names'])!=1192:
        raise ValueError('Unexpected upstream official NAVSIM scene filter')
    authors = {name:set(records[f'{name}_logs'])&set(nav['log_names']) for name in ('train','val')}
    sessions={part:{line.rsplit('_',2)[0] for line in logs} for part,logs in authors.items()}
    if authors['train']&authors['val'] or sessions['train']&sessions['val']:
        raise ValueError('Official scene filter train and validation groups are not distinct')
    matrix, project_sets, hashes = {},{},{}
    for split in ('TRAIN','TUNE'):
        folder = CORPUS/split
        payload = {}
        for key in ('token','log','session'):
            f = folder/f'{key}.npy'
            payload[key] = np.load(f,allow_pickle=False).astype(str)
            hashes[f'{split}/{key}.npy'] = sha(f)
        expected = 85813 if split=='TRAIN' else 17475
        if len(payload['token'])!=expected or len(set(payload['token']))!=expected:
            raise ValueError('Project dataset identities changed')
        if not np.all(payload['session']==np.asarray([line.rsplit('_',2)[0] for line in payload['log']])):
            raise ValueError('Project recording ID does not agree with the source log filename')
        project_sets[split] = set(payload['token'])
        matrix[split] = {}
        for name, logs in authors.items():
            hit = np.isin(payload['log'],list(logs))
            matrix[split][name] = {'tokens':int(hit.sum()),'logs':len(set(payload['log'][hit])),
                                  'recordings':len(set(payload['session'][hit]))}
        if sum(v['tokens'] for v in matrix[split].values())!=expected:
            raise ValueError('Every project row must map to an upstream split')
    if project_sets['TRAIN']&project_sets['TUNE'] or project_sets['TRAIN']|project_sets['TUNE']!=set(tokens):
        raise ValueError('Project TRAIN/TUNE union is not the same authored navtrain scene roster')
    return {'rows':matrix,'upstream_training_tokens':sum(by['train']['tokens'] for by in matrix.values()),
            'upstream_validation_tokens':sum(by['val']['tokens'] for by in matrix.values()),
            'upstream_recordings':{k:len(v) for k,v in sessions.items()},
            'simulator_runs':0,'tune_arrays_read':['token.npy','log.npy','session.npy'],'test_data_read':0,
            'source_files_sha256':{str(native):sha(native),str(log_split):sha(log_split),**hashes}}


def audit(args):
    package_runtime()
    split = restore_split()
    assets = {}
    for key,meta in RELEASES.items():
        path=ROOT/meta[0]
        assets[key]={**identity(path,meta),**inspect_weight(path)}
    other = [identity(path,AMBIGUOUS) for path in COPIES]
    other[0].update(inspect_weight(COPIES[0]))
    manifest = LOCAL_EXPORT/'manifest.json'
    config = LOCAL_EXPORT/'config.yaml'
    config_lines = [line.strip() for line in config.read_text().splitlines() if 'checkpoint_path:' in line]
    if config_lines!=['checkpoint_path: /mnt/workspace/DrivoR/model_weight/drivor_Nav1_25epochs.pth']:
        raise ValueError('Existing team export points to an unrecognized checkpoint path')
    blocked = split['rows']['TUNE']['train']['tokens'] > 0
    write(args.out,{'status':'BLOCK_CURRENT_PROJECT_TUNE' if blocked else 'UPSTREAM_TRAIN_SPLIT_DISJOINT',
          'upstream_source_commit':UPSTREAM_COMMIT,'release_assets':assets,
          'local_copies_of_trainval_variant':other,'splits':split,
          'total_downloaded_bytes':sum(a['bytes'] for a in assets.values()),
          'existing_team_export':{'manifest_sha256':sha(manifest),'config_sha256':sha(config),
             'scenes':read(manifest)['num_scenes'],'checkpoint_from_config':config_lines[0].split(': ',1)[1],
             'decision':'excluded; path names the unqualified 25-epoch checkpoint, no published 85k digest'},
          'created_utc':stamp()})


def smoke_cases(n):
    plan_path=PLAN/'plan.json'
    plan=read(plan_path)
    if plan['split']!='TRAIN' or plan['count']!=85813 or plan['full_count']!=85813:
        raise ValueError('Accept only the committed project TRAIN source')
    index = np.load(CORPUS/'TRAIN/index.npy',allow_pickle=False)
    tokens = np.load(CORPUS/'TRAIN/token.npy',allow_pickle=False).astype(str)
    membership=dict(zip(index.tolist(),tokens.tolist(),strict=True))
    chosen=[]
    for pos in np.linspace(0,len(plan['chunks'])-1,n,dtype=int):
        meta=plan['chunks'][pos]
        path=PLAN/f"{meta['name']}.json"
        if sha(path)!=meta['sha256']:
            raise ValueError('TRAIN source chunk changed')
        panel=read(path)
        row=panel[len(panel)//2]
        if membership.get(row['index'])!=row['token']:
            raise ValueError('Source case not included in frozen TRAIN')
        chosen.append(row)
    if len({row['session'] for row in chosen})!=n:
        raise ValueError('Use independent logs for the tiny technical panel')
    return chosen, sha(plan_path)


def observed_inputs(row, sensor, agent_input, *, frames=None, image_hashes=True):
    path=Path(row['raw_path'])
    root=Path(row['sensor_root'])
    if path.parent!=Path('/mnt/data/navsim/trainval_navsim_logs/trainval') or root!=Path('/mnt/data/navsim/trainval_sensor_blobs/trainval'):
        raise ValueError('Unexpected physical path in TRAIN manifest')
    if frames is None:
        with path.open('rb') as handle:
            frames=pickle.load(handle)
    k=row['frame_index']
    if k<3 or frames[k]['token']!=row['token']:
        raise ValueError('TRAIN raw frame identity changed')
    past=frames[k-3:k+1]
    required={'data_path','sensor2lidar_rotation','sensor2lidar_translation','cam_intrinsic','distortion'}
    restricted=[]
    images={}
    for j,frame in enumerate(past):
        expected=sensor.get_sensors_at_iteration(j)
        if set(expected)!=(set(CAMS) if j==3 else set()):
            raise ValueError('Only the four author anchor cameras are permitted')
        cams={}
        for name,spec in frame['cams'].items():
            if name.lower() in expected:
                relative=Path(spec['data_path'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Camera path must stay inside its declared sensor root')
                image=root/relative
                if not image.is_file():
                    raise FileNotFoundError(image)
                images[name]={'path':str(image)}
                if image_hashes:
                    images[name]['sha256']=sha(image)
                cams[name]={f:spec[f] for f in required}
            else:
                cams[name]={}
        restricted.append({**{key:frame[key] for key in STATE},'cams':cams,'lidar_path':""})
    if set(map(str.lower,images))!=set(CAMS):
        raise ValueError('Incomplete four-camera TRAIN input')
    return agent_input.from_scene_dict_list(restricted,root,4,sensor),images,[f['token'] for f in past]


def smoke(args):
    package_runtime()
    import timm
    import torch
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_agent import DrivoRAgent
    from navsim.common.dataclasses import AgentInput
    from navsim.planning.training.agent_lightning_module import AgentLightningModule
    import inspect

    if not Path(inspect.getfile(DrivoRAgent)).is_relative_to(UPSTREAM):
        raise ValueError('Actual native DrivoR source does not match the archived checkout')
    audit_receipt=read(args.audit)
    if audit_receipt['status']!='BLOCK_CURRENT_PROJECT_TUNE' or audit_receipt['upstream_source_commit']!=UPSTREAM_COMMIT:
        raise ValueError('Technical smoke must be annotated using the current split audit')
    if sha(BACKBONE)!=BACKBONE_SHA:
        raise ValueError('Local DINOv2 backbone changed')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4 if args.device=='cpu' else 1)
    if np.__version__.split('.')[0]=='1':
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    cases,plan_sha=smoke_cases(args.scenes)
    runs, inputs = {}, {}
    config_path=CONFIG/'common/agent/drivoR.yaml'
    for version in RELEASES:
        begin = monotonic()
        meta=RELEASES[version]; ckpt=ROOT/meta[0]; proof=identity(ckpt,meta)
        if torch.serialization.get_unsafe_globals_in_checkpoint(ckpt):
            raise ValueError('Verified checkpoint must be accepted by weights-only load')
        cfg=OmegaConf.load(config_path).config
        cfg.image_backbone.model_weights=str(BACKBONE)
        cfg.update(dict(zip(WFIELDS,WEIGHTS[version],strict=True)))
        agent=DrivoRAgent(config=cfg,lr_args={},checkpoint_path=str(ckpt),progress_bar=False)
        agent.initialize()  # native strict key match
        agent=agent.eval().to(args.device)
        official=AgentLightningModule(agent=agent,for_viz=False).eval()
        sensor=agent.get_sensor_config()
        result={}; refs={}; picks={}; deltas=[]; start=monotonic()
        if args.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        for row in cases:
            t=row['token']
            if t not in inputs:
                agent_in, images, history=observed_inputs(row,sensor,AgentInput)
                inputs[t]=(agent_in,images,history)
            agent_in=inputs[t][0]
            scratch={}
            for builder in agent.get_feature_builders():
                scratch.update(builder.compute_features(agent_in))
            features={key:value[None].to(args.device) for key,value in scratch.items()}
            if (features['image'].shape!=(1,4,3,672,1148) or features['ego_status'].shape!=(1,4,11)):
                raise ValueError('Unexpected native feature contract')
            with torch.inference_mode():
                native_ref=official.predict_step((features,{},[t]),0)[t]['trajectory'].poses
                output=agent(features)
                scores=output['pdm_score']
                idx=int(scores.argmax(1).item())
                selected=output['trajectory'][0].detach().cpu().numpy()
                if (selected.shape!=(8,3) or output['proposals'].shape!=(1,64,8,3)
                        or not torch.isfinite(scores).all() or not np.isfinite(selected).all()
                        or not np.array_equal(output['proposals'][0,idx].cpu().numpy(),selected)):
                    raise ValueError('Expected exactly the author model top proposal with eight finite SE(2) poses')
                delta=float(np.max(np.abs(selected-native_ref)))
                if delta>1e-6:
                    raise ValueError(f'Train wrapper and upstream predict_step differ by {delta} for {t}')
            result[t]=selected.tolist()
            refs[t]=native_ref.tolist()
            picks[t]=idx
            deltas.append(delta)
        elapsed=monotonic()-start
        runs[version]={'checkpoint':proof,'outcome':'NATIVE_TRAIN_PREDICTIONS_MATCH',
                       'author_scoring_weights':dict(zip(WFIELDS,WEIGHTS[version],strict=True)),
                       'scenes':len(result),'strict_load':True,'max_abs_pose_delta':max(deltas),
                       'selected_candidate_id_by_token':picks,'wrapper_trajectories':result,'upstream_trajectories':refs,
                       'two_forward_pass_seconds_including_input_feature_build':elapsed,
                       'total_wall_seconds_including_model_init':monotonic()-begin,
                       'peak_cuda_mem_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None}
        del official,agent,output,features
        if args.device=='cuda':
            torch.cuda.empty_cache()
    write(args.out,{'status':'TECHNICAL_TRAIN_ONLY_NOT_ADMISSIBLE_FOR_CURRENT_TUNE',
          'purpose':'No real evaluator scores, no full output export, no external teacher feature or training',
          'split':'TRAIN','audit_receipt_sha256':sha(args.audit),'source_commit':UPSTREAM_COMMIT,
          'official_agent_source_sha256':sha(Path(inspect.getfile(DrivoRAgent))),
          'official_predict_source_sha256':sha(Path(inspect.getfile(AgentLightningModule))),
          'author_config_sha256':sha(config_path),'source_tool_sha256':sha(Path(__file__)),
          'backbone_sha256':BACKBONE_SHA,'torch':torch.__version__,'timm':timm.__version__,
          'device':torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu','TRAIN_plan_sha256':plan_sha,
          'coordinate_frame':'anchor ego local x longitudinal, y lateral, heading radians; excluding current pose',
          'interval_seconds':.5,'horizon_seconds':4.,'teacher_input_count':4,
          'inputs':{t:{'camera_images':value[1],'history_tokens_oldest_to_anchor':value[2]} for t,value in inputs.items()},
          'runs':runs,'created_utc':stamp()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('audit','smoke'):
        worker=sub.add_parser(name)
        worker.add_argument('--out',required=True,type=Path)
        if name=='smoke':
            worker.add_argument('--audit',required=True,type=Path)
            worker.add_argument('--device',choices=('cuda','cpu'),default='cuda')
            worker.add_argument('--scenes',choices=range(4,11),type=int,default=6)
    args=parser.parse_args()
    {'audit':audit,'smoke':smoke}[args.command](args)


if __name__=='__main__':
    main()
