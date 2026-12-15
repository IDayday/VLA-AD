"""Paired, single-observation timing on the existing ReCogDrive sensor-to-plan entry points."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from features_online import FrozenReCogDrive, RawCases
from freeze_final import DEST
from score_pack import digest
from train_direct import dump

ROOT=Path('runtime/online-latency')


def read(p):return json.loads(p.read_text())


def panel():
    rows=read(Path('runtime/public_planner_teacher/value/panel512.json'))['sample']
    rows.sort(key=lambda x:hashlib.sha256(('270915|'+x['token']).encode()).digest())
    picked=[];sessions=set()
    for row in rows:
        if row['session'] in sessions:continue
        picked.append(row);sessions.add(row['session'])
        if len(picked)==28:break
    if len(picked)!=28:raise ValueError('Need 28 distinct training recordings')
    return picked


def arm(label):
    from continuous_policy import DrivingPolicy
    from features_native_il import NativeIL
    from raw_vlm import RawVLM
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    selection=read(DEST/'selection.json');name=selection['primary_name']
    stored=next(m for m in read(DEST/'models.json') if m['name']==name)
    if digest(Path(stored['checkpoint']))!=stored['sha256']:raise ValueError('Frozen head checksum changed')
    load_start=perf_counter()
    if label=='direct':front=RawVLM();head=DrivingPolicy(stored['checkpoint'])
    else:front=FrozenReCogDrive();head=NativeIL(seed=20261008)
    torch.cuda.synchronize();load_s=perf_counter()-load_start
    logs=RawCases();observations=[]
    for j,row in enumerate(panel()):
        torch.cuda.synchronize();begin=perf_counter()
        case,gt=logs.one(row,supervised=False)
        if gt is not None or case['token']!=row['token']:raise ValueError('Expected causal TRAIN observation only')
        opened=perf_counter()
        if label=='direct':rep=front.feature_tensors(case)
        else:rep=front.one(case,2800)
        torch.cuda.synchronize();encoded=perf_counter()
        if label=='direct':plan=head.from_features(rep['z'],rep['mask'],rep['aux'])
        else:plan=head.predict(rep['z'],rep['aux'],row['token'],0)
        torch.cuda.synchronize();end=perf_counter()
        if plan.shape!=(8,3) or not np.isfinite(plan).all():raise ValueError('Invalid timed output')
        observations.append({'token':row['token'],'recording':row['session'],'warmup':j<4,'log_s':opened-begin,
                             'frontend_s':encoded-opened,'head_s':end-encoded,'end_to_end_s':end-begin,
                             'image':str(case['images'][0]),'visible_tiles':int(rep['visual_tiles']),
                             'physical_sha256':hashlib.sha256(np.asarray(plan,dtype='<f4').tobytes()).hexdigest()})
    dump(ROOT/(label+'.json'),{'arm':label,'count':len(observations),'load_s':load_s,'observations':observations,
         'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
         'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'source_sha256':digest(Path(__file__))})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=('direct','public-il'));a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if a.arm:arm(a.arm);return
    for label in ('public-il','direct'):
        if not (ROOT/(label+'.json')).exists():subprocess.run([sys.executable,'-B','-u',__file__,'--arm',label],check=True)
    measurements={label:read(ROOT/(label+'.json')) for label in ('direct','public-il')}
    identity=lambda vals:[(r['token'],r['image'],r['visible_tiles'],r['warmup']) for r in vals['observations']]
    if identity(measurements['direct'])!=identity(measurements['public-il']):raise ValueError('Different observation workloads')
    out={}
    for label,receipt in measurements.items():
        warm=[r for r in receipt['observations'] if not r['warmup']]
        out[label]={k:{'median_ms':float(1000*np.median([r[k] for r in warm])),
                       'p90_ms':float(1000*np.quantile([r[k] for r in warm],.9))} for k in ('log_s','frontend_s','head_s','end_to_end_s')}
        out[label]['initialization_s']=receipt['load_s'];out[label]['peak_allocated_gib']=receipt['peak_allocated_gib']
    dump(Path('records/online-latency.json'),{'real_observations_per_arm':28,'excluded_warmup':4,'timed':24,'batch_size':1,
         'run_order':['public-il','direct'],'same_input_time_and_tiles':True,'results':out,'hardware':measurements['direct']['device'],
         'scope':'GPU-synchronized local paths including raw log access, image preprocessing, VLM and CPU plan return. Filesystem cache was not cleared.'})
    print(out,flush=True)


if __name__=='__main__':main()
