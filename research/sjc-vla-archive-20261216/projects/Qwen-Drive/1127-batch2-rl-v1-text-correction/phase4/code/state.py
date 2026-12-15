"""Persistent campaign state and submission of grounded, single-scene proposals."""
import argparse
import hashlib
import sys
import errno
import time
from functools import lru_cache
from pathlib import Path
STAGE=Path(__file__).resolve().parents[1]
DATA=STAGE/'work'
sys.path.insert(0,str(STAGE.parent/'phase3/code'))
from base import WORK3,SEEDS,MAIN_SEED,read as base_read,write as base_write,original,case,atomic
from batch_contract import exclusive

TRANSIENT={errno.ESTALE,errno.EIO,errno.ETIMEDOUT}
def retry_io(func,*args):
    for attempt in range(5):
        try:return func(*args)
        except OSError as exc:
            if exc.errno not in TRANSIENT or attempt==4:raise
            time.sleep(.2*2**attempt)
def read(path):return retry_io(base_read,path)
def write(path,obj):
    path=Path(path)
    if path.parent==DATA/'screen-incoming' and (DATA/'rotate').exists():
        path=DATA/'screen-hold'/path.name
    return retry_io(base_write,path,obj)

@lru_cache(maxsize=1024)
def inventory(token):
    # The original prompt, reasoning and all phase-three requests are frozen.
    e=read(WORK3/'evidence'/token/'ready.json')
    txt=e['reasoning'];prefix=e['assistant_text'][:-len(txt)]
    prior={read(f)['proposal']['text'] for f in (WORK3/'jobs'/token).glob('*/request.json')}
    return prefix,txt,prior

@lru_cache(maxsize=30000)
def immutable_request(path):return read(path)

def current_requests(token):
    d=DATA/'jobs'/token
    if not d.exists():return []
    # Each numbered subdirectory is created for an atomic request. Reconfirm the rare incomplete creation.
    paths=[]
    for child in d.iterdir():
        if not child.name.isdecimal():continue
        path=child/'request.json'
        try:immutable_request(path)
        except FileNotFoundError:continue
        paths.append(path)
    return paths

def enqueue(p):
    if (p/'decision.json').exists() or (p/'error.json').exists():return
    stamp=(p/'request.json').stat().st_mtime_ns
    name=f'{stamp:022d}-{p.parent.name}-{p.name}.json'
    queue=DATA/('rotation-hold' if (DATA/'rotate').exists() else 'incoming')
    if not (queue/name).exists():write(queue/name,str(p))

def submit(token,proposal_file):
    row=read(Path(proposal_file))
    assert row['token']==token and row['text']==row['text'].strip() and len(row['text'])>3
    assert '<' not in row['text'] and row.get('evidence') and row.get('strategy') and 'parent' in row
    roster=read(DATA/'roster.json'); assert token in roster
    direc=DATA/'jobs'/token
    prefix,old,earlier=inventory(token)
    txt=row['text']; full=prefix+txt
    assert txt!=old
    with exclusive(direc/'.lock',wait=True):
        current=current_requests(token)
        for p in current:
            if immutable_request(p)['text']==full:
                enqueue(p.parent);return str(p.parent)
        if txt in earlier:raise ValueError('duplicate prior candidate')
        if txt in roster[token]['historical_texts']:raise ValueError('duplicate three-seed historical candidate')
        limit=read(DATA/'policy.json')['per_scene_cap']
        if limit is not None and len(current)+roster[token]['prior_attempts']>=limit:raise ValueError('per-scene ceiling')
        if (DATA/'target-reached').exists():raise ValueError('campaign target reached')
        seq=max([int(p.parent.name) for p in current]+[0])+1
        p=direc/f'{seq:04d}'
        write(p/'request.json',{'token':token,'variant':str(seq),'text':full,'proposal':row})
        enqueue(p)
    return str(p)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('token');a.add_argument('proposal');ns=a.parse_args()
    print(submit(ns.token,ns.proposal),flush=True)
