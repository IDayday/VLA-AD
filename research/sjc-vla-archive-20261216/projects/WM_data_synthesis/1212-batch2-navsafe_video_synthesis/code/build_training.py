"""Verify rendered edits and write the existing nCoC NAVSIM training contract."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from camera import HEIGHT, HISTORY_INDICES, WIDTH, input_rgb, save_video, sha
from geometry import LABEL_TIME, Scene, VIEWS, angle_difference, heading, rotation, save_json
from package_edge import SLOTS, telephoto, telephoto_window
from prepare_inputs import TASK


def dump(path,payload):
    pending=path.with_suffix('.tmp')
    with pending.open('wb') as file:
        pickle.dump(payload,file,protocol=5)
    pending.replace(path)


def vehicle_color(edited, delta, exclusive):
    # Count strongly coloured changed pixels in the unoccluded part of the box.
    pixels=edited[exclusive & (delta.max(axis=2)>20)]
    if len(pixels)<300:
        return None
    red,green,blue=pixels.T
    return dict(warm=float(np.mean((red-blue>20)&(red-green>12))),
                blue=float(np.mean((blue-red>20)&(blue-green>8))))


def check_color_transfer(case, scores):
    refs={actor['ref']:actor['id'] for actor in case['actors']}
    if not {'car_1','car_2'} <= refs.keys():
        return
    def warm_only(track):
        return {entry['frame'] for entry in scores.get(track,[]) if entry.get('color')
                and entry['color']['warm']>=.20 and entry['color']['blue']<.03}
    if len(warm_only(refs['car_1']) & warm_only(refs['car_2']))>=2:
        raise ValueError(f'Both vehicle regions show the warm reference color in multiple frames: {case["sample_id"]}')


def edited_frames(case, cam, view, render, save_full):
    source=view['files']
    objects=view['objects']
    key=f'{case["sample_id"]}--{cam}'
    receipt=render/f'{key}.json'
    indices=range(len(source)) if save_full or objects else HISTORY_INDICES
    if not objects:
        return {i:input_rgb(source[i]) for i in indices},None
    proof=json.loads(receipt.read_text())
    if sha(render/f'{key}.mp4')!=proof['video_sha256'] or proof['sample_id']!=key:
        raise ValueError(f'Edited stream receipt differs for {key}')
    frames={}; scores={item['track_id']:[] for item in objects}
    actor_projections=np.asarray(view['projection_xyxy'])
    original_projections=np.asarray(view.get('recorded_projection_xyxy',[]))
    for i in indices:
        original=np.asarray(input_rgb(source[i]))
        with Image.open(render/key/f'{i:02d}.png') as im:
            revised=im.convert('RGB')
        edited=np.asarray(revised,dtype=np.int16)
        delta=np.abs(edited-original)
        allowed=np.zeros((HEIGHT,WIDTH),dtype=bool)
        for boxes in original_projections:
            x0,y0,x1,y1=boxes[i]
            if x1>x0:
                allowed[max(0,y0-14):min(HEIGHT,y1+14),max(0,x0-14):min(WIDTH,x1+14)]=True
        for j,(source_actor, boxes) in enumerate(zip(case['actors'],actor_projections,strict=True)):
            x0,y0,x1,y1=boxes[i]
            if x1<=x0:
                continue
            allowed[max(0,y0-14):min(HEIGHT,y1+14),max(0,x0-14):min(WIDTH,x1+14)]=True
            if i in HISTORY_INDICES and (x1-x0)*(y1-y0)>=160:
                exclusive=np.ones((y1-y0,x1-x0),dtype=bool)
                for k,(a,b,c,d) in enumerate(actor_projections[:,i]):
                    if j!=k and max(x0,a)<min(x1,c) and max(y0,b)<min(y1,d):
                        exclusive[max(y0,b)-y0:min(y1,d)-y0,max(x0,a)-x0:min(x1,c)-x0]=False
                if exclusive.mean()>=.40:
                    region=delta[y0:y1,x0:x1]
                    evidence=dict(frame=i,mean=float(region[exclusive].mean()))
                    if len(case['actors'])>1 and source_actor['ref'] in ('car_1','car_2'):
                        evidence['color']=vehicle_color(edited[y0:y1,x0:x1],region,exclusive)
                    scores[source_actor['id']].append(evidence)
        if delta[~allowed].any():
            raise ValueError(f'Composite changes background outside the projection in {key} frame {i}')
        frames[i]=revised
    check_color_transfer(case,scores)
    return frames,dict(receipt=str(receipt), scores=scores, render_seconds=proof['seconds'],
                       seed=proof['seed'], steps=proof['steps'])


def build_case(case,render,index,streams):
    key=case['sample_id']; source=Scene(case['log'],case['index'])
    root=TASK/'data/staged'/key
    if case['token']!=source.origin['token'] or case['t0_us']!=source.time_us:
        raise ValueError(f'Case token and source mismatch for {key}')
    score=case['selected']['native_metrics']
    if any(score[k]!=1. for k in ('no_at_fault_collisions','drivable_area_compliance',
                                  'driving_direction_compliance','traffic_light_compliance',
                                  'time_to_collision_within_bound')):
        raise ValueError(f'Published trajectory did not pass native safety replay for {key}')
    pixels=index/'pixels'; folder=pixels/key; folder.mkdir(parents=True,exist_ok=True)
    view_records={}; entries={j:{} for j in range(4)}; activity={item['id']:[] for item in case['actors']}
    streams.mkdir(parents=True,exist_ok=True)
    for cam in VIEWS:
        view=json.loads((root/f'{cam}.json').read_text())
        exposure=np.asarray(view['capture_us'])[list(HISTORY_INDICES)]
        key_times=np.asarray(view['time_us'])[list(HISTORY_INDICES)]
        if np.any(exposure>key_times) or np.any(key_times-exposure>112_000) or not (np.diff(exposure)>0).all():
            raise ValueError(f'Invalid source exposure for {key} {cam}')
        frames,edited=edited_frames(case,cam,view,render,True)
        params=tuple(np.r_[np.ravel(view['k']),np.ravel(np.asarray(view['lens_to_ego'])[:3,:3]),
                          np.asarray(view['lens_to_ego'])[:3,3],view['distortion']])
        for j,i in enumerate(HISTORY_INDICES):
            frame=folder/f'{cam}-{j}.png'; frames[i].save(frame)
            entries[j][cam]=(str(frame.relative_to(pixels)),params)
        for label, slot, source_cam in SLOTS:
            if source_cam!=cam:
                continue
            video=list(frames.values())
            if slot==6:
                video=[telephoto(frame,view['k']) for frame in video]
            pending=streams/f'{label}.tmp.mp4'
            save_video(video,pending,codec='libx264')
            pending.replace(streams/f'{label}.mp4')
        if edited:
            for object_id,scores in edited['scores'].items():
                activity[object_id].extend(scores)
        view_records[cam]=dict(actual_us=exposure.tolist(),model_generated=bool(edited),audit=edited,
                               intrinsics=view['k'],telephoto_crop=telephoto_window(WIDTH,HEIGHT,view['k']) if cam=='CAM_F0' else None)
    if any(len({s['frame'] for s in values if s['mean']>=4})<2 for values in activity.values()):
        raise ValueError(f'No meaningful edit in multiple training exposures of each target: {key}')
    nav=source.frames[source.index-3:source.index+1]
    xy=source.local_xy([frame['ego2global_translation'][:2] for frame in nav])
    yaws=[angle_difference(heading(rotation(frame['ego2global_rotation'])),source.yaw) for frame in nav]
    history=np.c_[xy,yaws].astype('float32')
    command=int(np.argmax(source.origin['driving_command']))
    labels=np.asarray(case['poses_local'],dtype=np.float32)
    if labels.shape!=(65,3) or not np.isfinite(labels).all() or not np.allclose(case['pose_time_s'],LABEL_TIME):
        raise ValueError(f'Wrong 6.4 second expert label in {key}')
    dump(index/f'{key}.inputs.pkl',(str(pixels),entries,{3:(history,command)}))
    dump(index/f'{key}.targets.pkl',{3:(np.rint(LABEL_TIME*1e6).astype(np.int64),labels)})
    return dict(sample_id=key,category=case['event']['kind'],scene_token=case['token'],log=case['log'],
                t0_us=case['t0_us'],row=[case['token'],key,3],views=view_records,video_dir=str(streams),
                allocation_spacing_us=case.get('allocation_spacing_us'),
                source_origin=case.get('origin'),map=case.get('map',source.origin['map_location']),
                inferred_roadblock=case.get('inferred_roadblock'),
                event_layout=case['event']['road_feature'],
                actor_references=[case.get('appearance_variants',{}).get(actor['id'],actor['ref']) for actor in case['actors']],
                expert=case['selected'],label_count=64,history_input_count=22)


def package_one(job):
    case,render,index,streams=job
    key=case['sample_id']
    renders=[file.read_text() for file in sorted(render.glob(f'{key}--*.json'))]
    signature=sha256(json.dumps(['vehicle-color-and-times-v3',case,renders],sort_keys=True).encode()).hexdigest()
    receipt=index/'checks'/f'{key}.json'
    if receipt.exists():
        result=json.loads(receipt.read_text())
        files=(index/f'{key}.inputs.pkl',index/f'{key}.targets.pkl',
               *(streams/f'{slot}.mp4' for slot,_,_ in SLOTS))
        if (result.pop('case_sha256',None)==signature and
                {'source_origin','map','event_layout','actor_references'}<=result.keys() and
                all(path.is_file() and path.stat().st_size for path in files) and
                all((index/'pixels'/key/f'{camera}-{i}.png').is_file() for camera in VIEWS for i in range(4))):
            return dict(result,allocation_spacing_us=case.get('allocation_spacing_us'),
                        inferred_roadblock=case.get('inferred_roadblock')),None
    try:
        result=build_case(case,render,index,streams)
    except (OSError,ValueError,LookupError) as error:
        return None,dict(sample_id=key,error=type(error).__name__,details=str(error))
    save_json(receipt,dict(result,case_sha256=signature))
    return result,None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path)
    parser.add_argument('render',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    output=args.output.resolve()
    index=output/'index'; index.mkdir(parents=True,exist_ok=True)
    cases=json.loads(args.cases.read_text())
    if len({row['token'] for row in cases})!=len(cases):
        raise ValueError('Duplicate base episode in a training index')
    jobs=[(case,args.render.resolve(),index,output/'streams'/case['sample_id']) for case in cases]
    if args.workers==1:
        packaged=list(map(package_one,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            packaged=list(pool.map(package_one,jobs,chunksize=2))
    results=[row for row,_ in packaged if row]
    rejects=[error for _,error in packaged if error]
    save_json(index/'assembly.json',dict(status='PASS' if not rejects else 'PARTIAL',
              accepted=len(results),requested=len(cases),rejected=rejects))
    if not results:
        raise ValueError(f'No edited episodes passed assembly: {rejects[:8]}')
    save_json(index/'manifest.json',results)
    save_json(index/'TRAIN.json',[row['row'] for row in results])
    print(f'PACKAGED {len(results)} nCoC training samples',flush=True)


if __name__=='__main__':
    main()
