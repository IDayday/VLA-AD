"""Package unedited real cameras with either human or verified revised supervision."""
from common import *
from geometry import Scene,read_db,rotation,heading,angle_difference,LABEL_TIME,VIEWS
from raw_sources import source_paths
from camera import image_shape
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pickle,argparse

@lru_cache(1)
def roots():return source_paths()

def pack_log(job):
    dest,group,*options=job
    rows=[];errors=[];packed={}
    raw_only=bool(options)
    cache=dest/(group[0]['log']+'.inputs.pkl')
    if raw_only and cache.is_file():
        items,errors=pickle.loads(cache.read_bytes())
        if set(items)|{e['key'] for e in errors}=={c['sample_id'] for c in group}:
            return list(items),errors
    try:
        dbs,dirs=roots()
        log=group[0]['log']
        with read_db(dbs[log]) as db:
            queries={}
            for cam in VIEWS:
                pairs=db.execute('SELECT i.timestamp,i.filename_jpg FROM image i JOIN camera c ON i.camera_token=c.token WHERE c.channel=? ORDER BY i.timestamp',(cam,)).fetchall()
                queries[cam]=(np.asarray([v[0] for v in pairs],np.int64),[v[1] for v in pairs])
        for case in group:
            key=case['sample_id']
            try:
                if case['actors'] or case['stage3_source'] not in ('real','relabel'):raise ValueError('Requires an unedited history')
                scene=Scene(log,case['index'])
                if scene.origin['token']!=case['token'] or scene.time_us!=case['t0_us']:raise ValueError('Mismatched scene')
                nav=scene.frames[scene.index-3:scene.index+1]
                xy=scene.local_xy([v['ego2global_translation'][:2] for v in nav])
                yaw=[angle_difference(heading(rotation(f['ego2global_rotation'])),scene.yaw) for f in nav]
                history=np.c_[xy,yaw].astype('float32')
                timestamps=scene.time_us+np.arange(-3,1)*500000
                cmd=int(np.argmax(scene.origin['driving_command']))
                if cmd!=case['command'] or len(nav)!=4:raise ValueError('Invalid navigation')
                images={i:{} for i in range(4)}
                captures=[]
                for camera in VIEWS:
                    ts,names=queries[camera]
                    idx=np.searchsorted(ts,timestamps,side='right')-1
                    if min(idx)<0 or len(set(idx))!=4 or max(timestamps-ts[idx])>112000:raise ValueError('Causal exposure unavailable')
                    captures.extend(ts[idx].tolist())
                    info=scene.origin['cams'][camera]
                    c2lidar=np.eye(4);c2lidar[:3,:3]=np.array(info['sensor2lidar_rotation']);c2lidar[:3,3]=info['sensor2lidar_translation']
                    transform=np.array(scene.origin['lidar2ego'])@c2lidar
                    # Keep raw pixels and raw intrinsics together. The existing loader
                    # constructs the calibrated telephoto crop and applies its resize.
                    params=tuple(np.r_[np.ravel(info['cam_intrinsic']),np.ravel(transform[:3,:3]),transform[:3,3],info['distortion']])
                    for i,k in enumerate(idx):
                        f=dirs[log]/Path(names[k]).relative_to(log)
                        if f.stat().st_size<512:raise FileNotFoundError(str(f))
                        images[i][camera]=(str(f),params)
                if raw_only:
                    packed[key]=(images,history,cmd,min(captures),max(captures),case['token'])
                    rows.append(dict(sample_id=key))
                    continue
                label=np.array(case['poses_local'],dtype='float32')
                if label.shape!=(65,3) or not np.isfinite(label).all() or not np.allclose(case['pose_time_s'],LABEL_TIME):raise ValueError('Invalid label')
                if case['stage3_source']=='real' and not np.allclose(label,scene.original(LABEL_TIME),atol=.0001):raise ValueError('Unexpected change in human trajectory')
                for name,obj in [('inputs',('/',images,{3:(history,cmd)})),('targets',{3:((LABEL_TIME*1e6).round().astype('int64'),label)})]:
                    final=dest/f'{key}.{name}.pkl'
                    data=pickle.dumps(obj,protocol=5)
                    if final.is_file():
                        if final.read_bytes()!=data:raise ValueError('Pre-existing example changed')
                    else:
                        tmp=final.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(final)
                rows.append(dict(sample_id=key,row=[case['token'],key,3],session=case['session'],t0_us=case['t0_us'],
                     category=case['event']['kind'],source=case['stage3_source'],origin=case['origin'],
                     start_us=min(captures),end_us=max(captures),log=log,map=case['map']))
            except (OSError,ValueError,IndexError,KeyError) as e:errors.append(dict(key=key,details=str(e)))
    except (OSError,ValueError,IndexError,KeyError) as e:
        done={r['sample_id'] for r in rows}
        errors.extend(dict(key=r['sample_id'],details=str(e)) for r in group if r['sample_id'] not in done)
    if raw_only:
        temp=cache.with_suffix('.tmp')
        temp.write_bytes(pickle.dumps((packed,errors),protocol=5))
        temp.replace(cache)
    return rows,errors

def pack(samples,folder,workers):
    dest=folder/'index'
    dest.mkdir(exist_ok=True,parents=True)
    by_log=defaultdict(list);order={}
    for i,r in enumerate(samples):
        order[r['sample_id']]=i;by_log[r['log']].append(r)
    if len({r['token'] for r in samples})!=len(samples):raise ValueError('Duplicate real windows')
    data=[];errors=[]
    roots()
    with ThreadPoolExecutor(workers) as pool:
        for n,(batch,failed) in enumerate(pool.map(pack_log,[(dest,v) for v in by_log.values()]),1):
            data.extend(batch);errors.extend(failed)
            if n%100==0:print('PACKED',n,len(by_log),len(data),len(errors),flush=True)
    data.sort(key=lambda r:order[r['sample_id']])
    save_json(dest/'TRAIN.json',[r['row'] for r in data])
    save_json(dest/'manifest.json',data)
    save_json(folder/'receipt.json',dict(status='PASS' if not errors else 'PARTIAL',sources=Counter(r['source'] for r in data),
                candidates=len(samples),accepted=len(data),errors=errors,checks='calibration, nonempty paths, causal exposures, original vs revised provenance'))
    print('REAL_INDEX',len(data),len(errors),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('out',type=Path);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    rows=[r for r in lines(args.input) if r['stage3_source'] in ('real','relabel')]
    pack(rows[:args.limit],args.out.resolve(),args.workers)
