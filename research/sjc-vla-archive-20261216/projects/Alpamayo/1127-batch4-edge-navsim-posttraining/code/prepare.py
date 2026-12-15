"""Create the common NAVTRAIN index. Keep model-visible inputs separate from human targets."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

TASK = Path(__file__).resolve().parents[1]
INDEX = TASK.parent.parent / 'ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json'
CAMERAS = ('CAM_L0','CAM_F0','CAM_R0','CAM_L2','CAM_R2','CAM_L1','CAM_R1')
FIELDS = ('cam_intrinsic','sensor2lidar_rotation','distortion')

def global_planar(frame):
    # Identical to Quaternion.yaw_pitch_roll[0] in NAVSIM's AgentInput.
    q = np.asarray(frame['ego2global_rotation'], dtype=np.float64)
    w,x,y,z = q / np.linalg.norm(q)
    yaw = np.arctan2(2*(w*z-x*y), 1-2*(y*y+z*z))
    return [*frame['ego2global_translation'][:2], yaw]

def local_poses(poses, origin):
    delta = poses-origin
    c,s = np.cos(origin[2]), np.sin(origin[2])
    delta[:,:2] = delta[:,:2] @ np.array([[c,-s],[s,c]])
    delta[:,2] = np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))
    return delta.astype('float32')

def one_log(item, out):
    path, rows = item
    with open(path,'rb') as stream:
        frames = pickle.load(stream)
    root = Path(rows[0][3]); log = Path(path).stem
    poses = np.array([global_planar(f) for f in frames])
    times = np.array([f['timestamp'] for f in frames],dtype=np.int64)
    links = np.array([a['sample_next']==b['token'] and b['sample_prev']==a['token'] for a,b in zip(frames, frames[1:])])
    # Never bridge a missing measurement at either end of a five-tenths second segment.
    links &= (np.diff(times)>400000) & (np.diff(times)<600000)
    listing = {cam:{p.name for p in (root/log/cam).glob('*.jpg')} for cam in CAMERAS}
    obs,targets,used,accepted,excluded = {},{},{},[],[]
    for split,token,i,_ in rows:
        if frames[i]['token'] != token: raise ValueError((log,i,token))
        if i<3 or i+13>=len(frames) or not links[i-3:i+13].all() or times[i+13]-times[i]<6400000:
            excluded.append((split,token,'window')); continue
        if any(Path(f['cams'][cam]['data_path']).name not in listing[cam] for f in frames[i-3:i+1] for cam in CAMERAS):
            excluded.append((split,token,'image')); continue
        command = np.asarray(frames[i]['driving_command'])
        if not (command.shape==(4,) and np.sum(command)==1 and np.max(command)==1):
            raise ValueError((token,command))
        obs[i] = (local_poses(poses[i-3:i+1],poses[i]),int(command.argmax()))
        for k in range(i-3,i+1):
            if k not in used:
                cams = frames[k]['cams']
                used[k] = {cam:(cams[cam]['data_path'], tuple(np.concatenate([np.asarray(cams[cam][f]).ravel() for f in FIELDS]))) for cam in CAMERAS}
        targets[i] = ((times[i:i+14]-times[i]),local_poses(poses[i:i+14],poses[i]))
        accepted.append((split,token,log,i))
    for suffix,value in [('inputs',(str(root),used,obs)),('targets',targets)]:
        dest = out/f'{log}.{suffix}.pkl'
        with dest.with_suffix('.tmp').open('wb') as stream: pickle.dump(value,stream,protocol=5)
        dest.with_suffix('.tmp').replace(dest)
    return accepted,excluded

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sample',action='store_true')
    args=parser.parse_args()
    out=TASK/'work'/('sample' if args.sample else 'index')
    out.mkdir(parents=True,exist_ok=True)
    data=json.loads(INDEX.read_bytes())
    groups=defaultdict(list)
    sessions={}
    for split,indices in data['indices'].items():
        sessions[split]={data['rows'][i]['session'] for i in indices}
        if split not in ('TRAIN','TUNE'): continue
        for i in indices:
            r=data['rows'][i]
            groups[r['raw_path']].append((split,r['token'],r['frame_index'],r['sensor_root']))
    assert all(not sessions[a]&sessions[b] for a,b in [('TRAIN','TUNE'),('TRAIN','TEST'),('TUNE','TEST')])
    if args.sample:
        groups={next(p for p,rs in groups.items() if rs[0][0]==split):next(rs for rs in groups.values() if rs[0][0]==split) for split in ('TRAIN','TUNE')}
    valid=defaultdict(list); rejected=[]
    with ProcessPoolExecutor(max_workers=2 if args.sample else 7) as pool:
        for n,(rows,bad) in enumerate(pool.map(partial(one_log,out=out),groups.items()),1):
            for split,token,log,i in rows: valid[split].append((token,log,i))
            rejected.extend(bad)
            if n%100==0: print(n,len(groups),flush=True)
    summary={'source_sha256':hashlib.sha256(INDEX.read_bytes()).hexdigest(),'logs':len(groups),'rejected':dict(Counter(f'{s}-{r}' for s,_,r in rejected)),'eligible':{},'sha256':{}}
    for split,rows in valid.items():
        assert len(rows)==len({r[0] for r in rows})
        f=out/f'{split}.json'; f.write_text(json.dumps(sorted(rows))+'\n')
        summary['eligible'][split]=len(rows); summary['sha256'][split]=hashlib.sha256(f.read_bytes()).hexdigest()
    (out/'exclusions.json').write_text(json.dumps(rejected))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=='__main__': main()
