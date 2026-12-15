"""Replay the already-qualified public teacher on the frozen NAVTEST observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from public_planner_teacher import CAMS, STATE, RELEASES, ROOT as PUBLIC, TASK, package_runtime
from public_planner_teacher_export import cached_frames, load_native, one as train_reference
from qwen_final_evaluation import world_binding
from qwen_isolated_final import read, sha, staged, store


ROOT = TASK/'runtime/extra-teacher-navtest'
SOURCE = TASK/'runtime/raw_vlm_causal_v1/TEST'
CONTRACT = TASK/'research/extra-teacher-benchmark.md'
SENSOR = Path('/mnt/data/navsim/test_sensor_blobs/test')
LOG = Path('/mnt/data/navsim/test_navsim_logs/test')


def roster():
    plan=read(SOURCE/'plan.json')
    rows=[]
    for c in plan['chunks']:
        path=SOURCE/(c['name']+'.json')
        if sha(path)!=c['sha256']:
            raise ValueError('Changed formal camera manifest')
        rows.extend(read(path))
    tokens=[r['token'] for r in rows]
    if len(rows)!=12146 or set(tokens)!=set(world_binding('TEST')) or len(set(tokens))!=len(tokens):
        raise ValueError('Incomplete NAVTEST teacher population')
    return rows


def predict(row, model, device, smoke_train=False):
    import torch
    path,root=Path(row['raw_path']),Path(row['sensor_root'])
    expected=(Path('/mnt/data/navsim/trainval_navsim_logs/trainval'),Path('/mnt/data/navsim/trainval_sensor_blobs/trainval')) if smoke_train else (LOG,SENSOR)
    if (path.parent,root)!=expected:
        raise ValueError('Unexpected declared raw recording or sensor root')
    frames = cached_frames(path)
    idx=row['frame_index']
    if idx<3 or frames[idx]['token']!=row['token']:
        raise ValueError('Recording frame or original token mismatch')
    restricted=[]
    current=[]
    for i,frame in enumerate(frames[idx-3:idx+1]):
        permitted=set(model['sensor'].get_sensors_at_iteration(i))
        if permitted!=(set(CAMS) if i==3 else set()):
            raise ValueError('Unexpected author input sensor schedule')
        cameras={}
        for name,spec in frame['cams'].items():
            if name.lower() not in permitted:
                cameras[name]={}
                continue
            relative=Path(spec['data_path'])
            if relative.is_absolute() or '..' in relative.parts or not (root/relative).is_file():
                raise ValueError('Missing registered camera')
            cameras[name]={key:spec[key] for key in ('data_path','cam_intrinsic','distortion','sensor2lidar_rotation','sensor2lidar_translation')}
            current.append(name.lower())
        restricted.append({**{key:frame[key] for key in STATE},'cams':cameras,'lidar_path':''})
    if set(current)!=set(CAMS) or len(current)!=4:
        raise ValueError('Author four-camera observation is incomplete')
    agent_input=model['input'].from_scene_dict_list(restricted,root,4,model['sensor'])
    inputs={}
    for builder in model['agent'].get_feature_builders():
        inputs.update(builder.compute_features(agent_input))
    if inputs['image'].shape!=(4,3,672,1148) or inputs['ego_status'].shape!=(4,11):
        raise ValueError('Different author preprocessing')
    with torch.inference_mode():
        result=model['native_predictor'].predict_step(({k:x[None].to(device) for k,x in inputs.items()},{},[row['token']]),0)
    plan=np.asarray(result[row['token']]['trajectory'].poses,dtype=np.float32)
    if plan.shape!=(8,3) or not np.isfinite(plan).all():
        raise ValueError('Invalid teacher output')
    return plan


def setup():
    from time import monotonic
    package_runtime()
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if np.__version__.startswith('1.'):
        sys.modules.setdefault('numpy._core.numeric',np.core.numeric)
    return load_native('v1','cuda:0',monotonic())


def engineering():
    model=setup()
    test=roster()
    panel=read(PUBLIC/'value/panel512.json')['sample']
    train=[panel[k] for k in (0,170,340,511)]
    checked,live={},{}
    for r in train:
        out=predict(r,model,'cuda:0',True)
        ref=train_reference(r,model,'cuda:0')
        if not np.array_equal(out,ref):
            raise ValueError('Released TRAIN entry and the shared observation path disagreed')
        checked[r['token']]=out.tolist()
    for r in (test[0],test[-1]):
        live[r['token']]=predict(r,model,'cuda:0').tolist()
    ROOT.mkdir(parents=True,exist_ok=True)
    store(ROOT/'gate.json',{'status':'FOUR_TRAIN_SAME_AND_TWO_NAVTEST_OBSERVATION_ONLY','native':model['identity'],
        'source_sha256':sha(Path(__file__)),'contract_sha256':sha(CONTRACT),'train_reference':checked,
        'navtest_inputs_only':live,'navtest_scores_opened':False})


def worker(lane,total):
    model=setup();cases=roster()
    keys=[r for i,r in enumerate(cases) if (i//32)%total==lane]
    destination=ROOT/'lanes'/f'{lane:03d}'
    with staged(destination) as temp:
        forecasts=np.stack([predict(r,model,'cuda:0') for r in keys])
        path=temp/'predictions.npz'
        np.savez(path,token=[r['token'] for r in keys],plan=forecasts)
        store(temp/'complete.json',{'rank':lane,'lanes':total,'rows':len(keys),'sha256':sha(path),
                                    'native':model['identity'],'source_sha256':sha(Path(__file__))})


def launch():
    import torch
    gate=read(ROOT/'gate.json')
    if gate['source_sha256']!=sha(Path(__file__)) or gate['contract_sha256']!=sha(CONTRACT):
        raise ValueError('Teacher engineering identity changed')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(set(devices))!=16 or torch.cuda.device_count()!=16:
        raise ValueError('Formal teacher replay requires 16 assigned accelerators')
    throughput=read(PUBLIC/'production-throughput-v1/acceptance.json')
    multi=throughput['chosen']
    if throughput['status']!='compared_actual_16_ppus' or multi not in (1,2,4):
        raise ValueError('Unqualified teacher concurrency')
    total=16*multi
    (ROOT/'logs').mkdir(parents=True,exist_ok=True)
    def run(i):
        if (ROOT/'lanes'/f'{i:03d}'/'complete.json').is_file():
            return
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i%16])
        with (ROOT/'logs'/f'{i:02d}.log').open('a') as out:
            subprocess.run([sys.executable,'-B',str(Path(__file__)),'worker','--rank',str(i),'--lanes',str(total)],
                           env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=total) as pool:
        list(pool.map(run,range(total)))
    merged={}
    for i in range(total):
        path=ROOT/'lanes'/f'{i:03d}'
        step=read(path/'complete.json');p=path/'predictions.npz'
        if (step['rank']!=i or step['lanes']!=total or step['sha256']!=sha(p) or step['source_sha256']!=sha(Path(__file__))
                or step['native']['checkpoint_sha256']!=RELEASES['v1'][2]):
            raise ValueError('Unbound teacher output')
        with np.load(p,allow_pickle=False) as archive:
            for k,plan in zip(archive['token'],archive['plan'],strict=True):
                if str(k) in merged:
                    raise ValueError('Duplicate formal input')
                merged[str(k)]=plan.tolist()
    if set(merged)!=set(world_binding('TEST')) or any(merged[k]!=value for k,value in gate['navtest_inputs_only'].items()):
        raise ValueError('Formal teacher coverage or two engineering witnesses changed')
    store(ROOT/'TEST-plans.json',merged)
    store(ROOT/'complete.json',{'status':'NATIVE_PUBLIC_TEACHER_FULL_NAVTEST','rows':len(merged),'lanes':total,
                                'plans_sha256':sha(ROOT/'TEST-plans.json'),'gate_sha256':sha(ROOT/'gate.json')})


def score(version):
    from qwen_final_score import evaluate_exact,check_output
    proof=read(ROOT/'complete.json'); path=ROOT/'TEST-plans.json'
    if proof['plans_sha256']!=sha(path):
        raise ValueError('Teacher predictions changed')
    dest=TASK/'results/extra-teacher-benchmark'/version
    with staged(dest) as stage:
        out=stage/'official';meta={'native-v1-85k':{'path':str(path),'sha256':sha(path)}}
        args=SimpleNamespace(protocol=version,split='TEST',output=out,smoke=False,panel=None,workers=24,
                             verify_scenes=4,predictions=[f'native-v1-85k={path}'])
        evaluate_exact(args)
        receipt=check_output(out,version,'TEST',sorted(world_binding('TEST')),meta,smoke=False)
        store(stage/'complete.json',{'native':receipt,'score':read(out/'complete.json')['models']['native-v1-85k']['value'],
                                     'external_non_vla_reference':True,'source_sha256':sha(Path(__file__))})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('engineering','worker','launch','score'))
    ap.add_argument('--rank',type=int);ap.add_argument('--lanes',type=int)
    ap.add_argument('--version',choices=('v1','v2'))
    args=ap.parse_args()
    if args.mode=='engineering':
        engineering()
    elif args.mode=='worker':
        worker(args.rank,args.lanes)
    elif args.mode=='launch':
        launch()
    else:
        score(args.version)
