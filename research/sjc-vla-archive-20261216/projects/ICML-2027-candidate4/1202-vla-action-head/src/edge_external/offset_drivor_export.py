"""Native four-camera DrivoR release inference on a fixed real paired source cohort."""

import argparse
from pathlib import Path
import os
import sys
from time import monotonic

import numpy as np

import offset_native_cache as offsets
from gtrs_teacher_source import TASK,read,verify,write

ROOT=offsets.OUT/'drivor-release-pilot'
SPEC=ROOT/'sealed.json'
SOURCE=TASK/'src'
VERSIONS=('v1','v2')
REG=TASK/'research/edge-external-offset-drivor-protocol.md'
CAM=('cam_f0','cam_b0','cam_l0','cam_r0')


def root_data():
    _,source=offsets.roster('fit')
    return source


def frame(row, side):
    p=row[side]
    path=Path(p['raw_path'])
    frames=offsets.raw(path)
    i=p['frame_index']
    if i<3 or frames[i]['token']!=p['token'] or frames[i]['timestamp']!=row['initial_states'][offsets.SCOPES.index(side)]['timestamp']:
        raise ValueError('Cannot align the public policy input to the genuine shifted state clock')
    return p,path,i,frames[i-3:i+1]


def four_camera_refs(observation,past):
    camera={}
    root=Path(observation['sensor_root'])
    for k,v in past[3]['cams'].items():
        if k.lower() not in CAM:
            continue
        route=v['data_path']
        if route is None:
            raise FileNotFoundError(f'Missing true 4-camera frame {k}')
        rel=Path(route)
        full=root/rel
        if rel.is_absolute() or '..' in rel.parts or not full.is_file():
            raise FileNotFoundError(f'Unavailable authorized source camera {full}')
        camera[k]=offsets.bind(full)
    if set(map(str.lower,camera))!=set(CAM):
        raise ValueError('Wrong author exact four-camera front/back/left/right')
    return camera


def freeze():
    ROOT.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(SOURCE))
    from public_planner_teacher import RELEASES,ROOT as CHECKPOINTS,identity,UPSTREAM,UPSTREAM_COMMIT,CONFIG
    from public_planner_teacher_export import verify_audit

    native=read(offsets.BINDING)
    parent={r['token']:r for r in native['TRAIN']}
    cases=root_data()
    included=[]
    skipped=[]
    selected_logs=set()
    selected=read(offsets.ROSTER)['source_roles']['fit']
    for i in selected:
        row=cases[i]
        orig=row['clean']
        if row['recording'] in selected_logs or orig['token'] not in parent:
            continue
        a=parent[orig['token']]
        v1=a['cache_v1']
        if v1 is None or not Path(v1).is_file():
            continue
        views={}
        try:
            for state in offsets.SCOPES:
                raw,p,n,past=frame(row,state)
                views[state]={'four_cameras':four_camera_refs(raw,past),'recording_log':offsets.bind(p),'same_t0_token':raw['token'],
                    'ego_and_camera_history_tokens':[r['token'] for r in past],'t0_timestamp_us':past[3]['timestamp']}
            if a['log_name']!=Path(orig['raw_path']).stem:
                raise ValueError('Exact parent token tied to another official log')
        except (ValueError,FileNotFoundError) as e:
            skipped.append({'row':i,'status':'observations_missing_or_wrong_native_log','reason':str(e)})
            continue
        included.append({'source_index':i,'recording':row['recording'],'controls':views,
                          'official_parent_v1_cache':offsets.bind(Path(v1))})
        selected_logs.add(row['recording'])
        if len(included)==24:
            break
    if len(included)!=24:
        raise ValueError('Not enough source-only cases with both real four-camera observations and exact native parent v1 cache')
    audit=TASK/'records/public-planner-teacher-audit.json'
    proof=verify_audit(audit)
    decision=read(audit)
    author_counts=None
    if decision['status']!='BLOCK_CURRENT_PROJECT_TUNE':
        raise ValueError('Source teacher role and audit did not correspond to documented restrictions')
    lock={'study':offsets.bind(REG),'prior_frozen_source':offsets.bind(offsets.ROSTER),
          'source_native_cache_gate':offsets.bind(offsets.OUT/'gate/complete.json'),
          'published_checkpoints':{k:identity(CHECKPOINTS/m[0],m) for k,m in RELEASES.items()},
          'original_public_model_audit_sha':proof,'upstream_commit':UPSTREAM_COMMIT,
          'author_architecture':offsets.bind(UPSTREAM/'navsim/agents/drivoR/drivor_agent.py'),'author_yaml':offsets.bind(CONFIG/'common/agent/drivoR.yaml'),
          'cases':included,'skipped_before_sampling_for_unavailable_source_identity':skipped,
          'source_policy_visibility':'Four current 4-camera views and causal history. No future or metric cache in prediction.',
          'moved_v1_policy':'Raw source supplies only +4.0s observations while native v1 requires +5.0s. Do not score moved v1.'}
    if SPEC.exists() and read(SPEC)!=lock:
        raise ValueError('Do not change two released teachers after selected source observations')
    if not SPEC.exists():
        write(SPEC,lock)


def private_teacher_runtime():
    sys.path.insert(0,str(SOURCE))
    from public_planner_teacher import UPSTREAM,TEAM_DRIVOR

    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
                      OPENSCENE_DATA_ROOT='/mnt/data/navsim',NUPLAN_MAPS_ROOT='/mnt/data/navsim/maps',
                      NUPLAN_MAP_VERSION='nuplan-maps-v1.0',NAVSIM_DEVKIT_ROOT=str(UPSTREAM),
                      NAVSIM_EXP_ROOT=str(ROOT))
    for key in ('TMPDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR'):
        p=ROOT/'cache'/key.lower()
        p.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(p)
    sys.path[:0]=[str(UPSTREAM),str(TEAM_DRIVOR/'nuplan-devkit'),
        '/mnt/workspace/Alpamayo/1121-first-baselines/work/navsim/deps',
        '/mnt/workspace/Alpamayo/1121-first-baselines/work/hugsim/runtime/deps']


def actor_input(model,row,side,expected):
    place,log,n,past=frame(row,side)
    current=four_camera_refs(place,past)
    if expected['four_cameras']!=current or expected['recording_log']!=offsets.bind(log):
        raise ValueError('Changed original source camera bytes or source log')
    sensor=model['sensor']
    source=[]
    legal={'data_path','sensor2lidar_rotation','sensor2lidar_translation','cam_intrinsic','distortion'}
    for j,f in enumerate(past):
        required=sensor.get_sensors_at_iteration(j)
        if set(required)!=(set(CAM) if j==3 else set()):
            raise ValueError('Changed author four-camera native profile')
        cameras={name:{key:spec[key] for key in legal} if name.lower() in required else {} for name,spec in f['cams'].items()}
        keys=('ego2global_translation','ego2global_rotation','ego_dynamic_state','driving_command')
        source.append({**{k:f[k] for k in keys},'cams':cameras,'lidar_path':''})
    return model['input'].from_scene_dict_list(source,Path(place['sensor_root']),4,sensor)


def run(device,smoke=False):
    import torch

    private_teacher_runtime()
    from public_planner_teacher import WEIGHTS,WFIELDS
    from public_planner_teacher_value import teachers

    torch.set_num_threads(4 if device=='cpu' else 1)
    torch.backends.cuda.matmul.allow_tf32=False
    if device=='cuda' and (torch.cuda.device_count()!=1 or 'PPU' not in torch.cuda.get_device_properties(0).name):
        raise ValueError('Use the one authorized DSW physical device for this small source control')
    lock=read(SPEC)
    authored,builder=teachers(device)
    root_data_rows=root_data()
    feature_path=offsets.SOURCE/'captures/fit/aux.npy'
    verify(feature_path,read(feature_path.with_name('complete.json'))['files']['aux'])
    causal=np.load(feature_path,mmap_mode='r',allow_pickle=False)
    times=monotonic()
    records=[]
    for i,experiment in enumerate(lock['cases'][:2] if smoke else lock['cases']):
        pos=experiment['source_index']
        row=root_data_rows[pos]
        views={}
        for j,side in enumerate(offsets.SCOPES):
            check=experiment['controls'][side]
            inp=actor_input(authored['v1'],row,side,check)
            feat=builder.compute_features(inp)
            if feat['image'].shape!=(4,3,672,1148) or feat['ego_status'].shape!=(4,11):
                raise ValueError('Changed original authored four-camera feature contract')
            ego=feat['ego_status'].numpy()
            raw_obs=np.concatenate((ego[:,:3].ravel(),ego[-1,7:],ego[-1,3:7],ego[-1,7:]))
            aux_delta=float(np.max(np.abs(raw_obs-causal[pos,j])))
            if aux_delta>1e-5:
                raise ValueError(f'Released teacher sees a different causal reference frame: {side}/{aux_delta}')
            model_inputs={k:x[None].to(device) for k,x in feat.items()}
            labels={}
            for version,m in authored.items():
                with torch.inference_mode():
                    native=m['agent'](model_inputs)
                    proposals=native['proposals']
                    scores=native['pdm_score']
                    plan=native['trajectory'][0].detach().cpu().numpy()
                    pick=int(scores.argmax(1).item())
                    if (plan.shape!=(8,3) or not np.isfinite(plan).all() or proposals.shape!=(1,64,8,3)
                            or not np.array_equal(plan,proposals[0,pick].cpu().numpy())):
                        raise ValueError('Expected frozen model-native top-1 full plan')
                    if i in (0,7):
                        t=check['same_t0_token']
                        reference=m['native_predictor'].predict_step((model_inputs,{},[t]),0)[t]['trajectory'].poses
                        if not np.array_equal(plan,reference):
                            raise ValueError('Native release code produces different actual trajectories')
                    labels[version]={'proposal_index':pick,'actual_pose_sequence':plan.tolist(),
                         'published_component_weights':dict(zip(WFIELDS,WEIGHTS[version],strict=True))}
            views[side]={'control':check,'predicted':labels,'same_G2_aux_max':aux_delta}
        records.append({'pair':experiment,'actual':views})
        if i%8==0 or smoke:
            print(i+1,len(lock['cases']),flush=True)
    file=ROOT/('actual-release-smoke.json' if smoke else 'actual-release-predictions.json')
    write(file,{'real_policy_sources':{k:row['identity'] for k,row in authored.items()},'physical_receipt':offsets.bind(SPEC),
         'input_causal_state_vla_audit':offsets.bind(feature_path),'actual_matched_pairs':records,'wall_seconds':monotonic()-times,
         'no_evaluation_signal_entered_release_model':True,'device':device})
    print(file,len(records),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=('freeze','smoke','predict'))
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    selected=cli.parse_args()
    if selected.step=='freeze':
        freeze()
    else:
        run(selected.device,selected.step=='smoke')
