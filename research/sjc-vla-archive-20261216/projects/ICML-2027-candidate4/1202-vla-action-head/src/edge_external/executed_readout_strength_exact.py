"""Certify the single teacher half-strength policy under the real HUG batch-one CPU profile."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from executed_readout_intensity import OUT as STUDY, TASK, bind, mapper, array
from executed_readout import Actor
from gtrs_teacher_source import digest, read, verify, write
from source_clearance_screen import recording_bootstrap

NAME='executed-loss-teacher-t500'
CONTROL='executed-loss-teacher-reference'
NAMES=(NAME,CONTROL)
ROOT=TASK/'runtime/edge-external/executed-readout-strength-exact'
MANIFEST=ROOT/'frozen-policy.json'
NAV=ROOT/'official/TEST'
ENTRY={NAME:STUDY/'policies'/NAME/'hug-entry.json',
       CONTROL:STUDY.with_name('executed-readout-training')/'policies'/CONTROL/'hug-entry.json'}
PREV=STUDY/'official/TEST'


def freeze():
    ROOT.mkdir(exist_ok=True,parents=True)
    for file in ENTRY.values():
        entry=read(file)
        for key in ('plugin','weights'):
            verify(Path(entry[key]),entry[key+'_sha256'])
    result={'name':NAME,'matched_t0_control':CONTROL,'same_entry_as_intensity':{k:bind(p) for k,p in ENTRY.items()},'prior_batch_scored':bind(PREV/'complete.json'),
            'single_nomination':True,'head_CPU_threads':1,'batch_size':1,
            'same_WOD_due_to_batched_one_original':bind(STUDY/'WOD/causal-replay.json')}
    if MANIFEST.exists() and read(MANIFEST)!=result:
        raise ValueError('New strength nomination must keep the existing actor identity')
    if not MANIFEST.exists():
        write(MANIFEST,result)


def inputs():
    src=mapper('TEST')
    t=array('TEST','token').astype(str)
    aux=np.array(array('TEST','aux'),copy=True)
    if len(t)!=12146 or not np.array_equal(src.tokens.astype(str),t) or aux.shape!=(len(t),24):
        raise ValueError('Changed accepted causal NAVTEST population')
    return src,t,aux


@torch.inference_mode()
def replay(rows):
    torch.set_num_threads(1)
    src,_,aux=inputs()
    feat=src.gather(rows)
    actors={k:Actor(Path(read(p)['weights'])) for k,p in ENTRY.items()}
    outputs={name:np.stack([actor(feat['z'][i:i+1],feat['query'][i:i+1],torch.from_numpy(aux[r:r+1]))[0].numpy()
                            for i,r in enumerate(rows)]) for name,actor in actors.items()}
    return rows,outputs


def export():
    src,keys,_=inputs()
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        data=list(pool.map(replay,np.array_split(np.arange(len(keys)),8)))
    updated={k:np.full((len(keys),8,3),np.nan,np.float32) for k in NAMES}
    for i,v in data:
        for name,path in v.items():
            updated[name][i]=path
    NAV.mkdir(exist_ok=True,parents=True)
    files={}
    differences={}
    old_unsigned=read(PREV/'exports.json')['files']
    for name,forecast in updated.items():
        if not np.isfinite(forecast).all():
            raise ValueError('Partial actual deployed prediction')
        old=PREV/f'{name}.json'
        verify(old,old_unsigned[name])
        d=read(old)
        first=np.asarray([d[t] for t in keys],np.float32)
        err=forecast-first
        err[...,2]=np.arctan2(np.sin(err[...,2]),np.cos(err[...,2]))
        m=np.linalg.norm(err[...,:2],axis=-1).max(1)
        path=NAV/f'{name}.json'
        write(path,dict(zip(keys.tolist(),forecast.tolist(),strict=True)))
        files[name]=digest(path)
        differences[name]={'exact_prediction_changes_over_1cm':int((m>.01).sum()),
                           'actual_max_difference_m_or_rad':float(np.abs(err).max()),'compared_to_receipt':bind(old)}
    write(NAV/'exports.json',{'rows':len(keys),'bound':digest(MANIFEST),'files':files,'aliases':{k:k for k in files},
                             'causal_features':src.plan_sha,'service_changes':differences})


def score(proto):
    import official

    official.ROOT=ROOT
    official.score('TEST',proto)


def report():
    from source_clearance_full_pair import load

    lines={}
    tracks=None
    for proto in ('v2','v1'):
        old=PREV/f'native-{proto}'
        new=NAV/f'native-{proto}'
        exact_rows={}
        measures={}
        for name in NAMES:
            prior,a,_=load(old,name)
            exact,b,_=load(new,name)
            keys=sorted(a)
            if keys!=sorted(b):
                raise ValueError('Different complete native scene cohort')
            if tracks is None:
                tracks=np.asarray([b[t]['log_name'].rsplit('_',2)[0] for t in keys])
            delta=np.asarray([100*(float(b[t]['score'])-float(a[t]['score'])) for t in keys])
            if abs(delta.mean()-(exact['value']-prior['value']))>1e-8:
                raise ValueError('Native difference differs from official scores')
            exact_rows[name]=np.asarray([float(b[t]['score']) for t in keys])
            measures[name]={'score':exact['value'],'batch32_original':prior['value'],'paired_delta':float(delta.mean()),
                         **recording_bootstrap(delta,tracks)}
        x=100*(exact_rows[NAME]-exact_rows[CONTROL])
        lines[proto]={'models':measures,'actual_same_teacher_vs_t0':{'paired_delta':float(x.mean()),
                      **recording_bootstrap(x,tracks)},'receipt':bind(new/'complete.json')}
    write(NAV/'complete.json',{'exact_HUG_entries':{k:bind(p) for k,p in ENTRY.items()},'nomination':NAME,
           'matched_t0_control':CONTROL,'native':lines,'B_qualifies':lines['v2']['models'][NAME]['score']>=92.,
           'same_forecasts':{k:bind(NAV/f'{k}.json') for k in NAMES},'original_WOD_real_frames':bind(STUDY/'WOD/complete.json'),
           'exact_replay':bind(NAV/'exports.json')})

    print(lines,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','export','v1','v2','report'))
    k=p.parse_args().mode
    {'freeze':freeze,'export':export,'v1':lambda:score('v1'),'v2':lambda:score('v2'),'report':report}[k]()
