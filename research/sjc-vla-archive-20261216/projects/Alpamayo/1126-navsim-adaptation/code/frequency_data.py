"""Match NAVSIM keys to locally extracted nuPlan 10 Hz history. Never cross the anchor."""
from collections import defaultdict
from pathlib import Path
import json
import pickle
import sqlite3

import numpy as np

from cohorts import TASK, make

CAMS=['CAM_F0','CAM_L0','CAM_R0','CAM_L2','CAM_R2']
def match(case,folder):
    seq=pickle.loads(Path(case['raw_path']).read_bytes())
    frame=seq[case['frame_index']]
    assert frame['token']==case['token']
    log=case['log_name']
    dbpath=Path('/mnt/data/nuplan-full/full_root/splits/trainval')/(log+'.db')
    if not dbpath.is_file():
        return None
    base=folder.parent
    t0=int(frame['timestamp'])
    times={}
    with sqlite3.connect(f'file:{dbpath}?mode=ro&immutable=1',uri=True) as db:
        for name in CAMS:
            anchor=frame['cams'][name]['data_path']
            curr=db.execute('select timestamp, camera_token from image where token=?',(bytes.fromhex(Path(anchor).stem),)).fetchone()
            if curr is None or abs(curr[0]-t0)>100000:
                return None
            # Exact identity of the data domains at the shared observation.
            if (base/anchor).read_bytes()!=(Path(case['sensor_root'])/anchor).read_bytes():
                return None
            rows=db.execute('select timestamp,filename_jpg from image where camera_token=? and timestamp between ? and ? order by timestamp',(curr[1],curr[0]-2200000,min(t0,curr[0]))).fetchall()
            if not rows:
                return None
            reference=rows[-1][0]
            slots={}
            for offset in (0,-100000,-200000,-300000,-500000,-1000000,-2000000):
                target=reference+offset
                t,filename=min(rows,key=lambda r:abs(r[0]-target))
                if abs(t-target)>50000 or not (base/filename).is_file():
                    return None
                slots[str(offset)]=[t,str(base/filename)]
            times[name]=slots
    return dict(case,t0=t0,dense=times,db=str(dbpath))

if __name__=='__main__':
    folders={}
    for root in [Path('/mnt/data/nuplan'),Path('/mnt/data/nuplan-full/unzip')]:
        for d in root.glob('*train_camera_*'):
            if d.is_dir():
                folders.update((p.name,p) for p in d.iterdir() if p.is_dir())
    grouped=defaultdict(list)
    for c in make('TUNE',256):
        grouped[c['log_name']].append(c)
    out=[]
    rejects={}
    for log,cases in grouped.items():
        if log not in folders:
            rejects[log]='missing extracted log'
            continue
        try:
            batch=[match(c,folders[log]) for c in cases]
        except FileNotFoundError as e:
            rejects[log]='missing '+str(e.filename)
            continue
        if not all(batch):
            rejects[log]='anchor or 10 Hz coverage'
            continue
        out.extend(batch)
        if sum(c['endpoint'] for c in out) >= 32:
            break
    root=TASK/'work/frequency'
    root.mkdir(exist_ok=True)
    for k,v in [('dev',out),('smoke',out[:2]),('exclusions',rejects)]:
        (root/(k+'.json')).write_text(json.dumps(v,indent=1))
    print('Endpoints',sum(c['endpoint'] for c in out),'cases',len(out))
