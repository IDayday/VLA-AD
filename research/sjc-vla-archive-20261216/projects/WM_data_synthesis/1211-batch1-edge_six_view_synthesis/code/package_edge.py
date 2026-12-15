"""Publish the three samples in the existing Edge NAVSIM training index format."""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from camera import HEIGHT, HISTORY_INDICES, WIDTH, input_rgb, save_video, sha
from geometry import TASK, VIDEO_TIME, VIEWS, Scene, angle_difference, heading, rotation, save_json


SLOTS = [('front_wide',1,'CAM_F0'),('front_tele',6,'CAM_F0'),('left_front',0,'CAM_L0'),
         ('right_front',2,'CAM_R0'),('left_rear',3,'CAM_L2'),('right_rear',5,'CAM_R2')]


def telephoto_window(width, height, k):
    w = round(2*k[0][0]*np.tan(np.deg2rad(15)))
    h = round(w*height/width)
    if not (0<w<=width and 0<h<=height):
        raise ValueError('Invalid calibrated crop')
    left=max(0,min(width-w,round(k[0][2]-w/2)))
    top=max(0,min(height-h,round(k[1][2]-h/2)))
    return left, top, w, h


def telephoto(image,k):
    width, height = image.size
    left, top, w, h = telephoto_window(width, height, k)
    return image.crop((left,top,left+w,top+h)).resize((width,height),Image.Resampling.BILINEAR)


def dump(path,payload):
    with path.with_suffix('.tmp').open('wb') as stream:
        pickle.dump(payload,stream,protocol=5)
    path.with_suffix('.tmp').replace(path)


def frames_for(kind,cam,meta,seed=42):
    root=TASK/'data/vace' if seed==42 else TASK/'data/vace-alternatives'/str(seed)
    revised = root/f'{kind}-{cam}'
    expects_edit = any(actor['frames'] for actor in meta['actors'])
    result = []
    receipt = None
    if expects_edit:
        receipt = json.loads(revised.with_suffix('.json').read_text())
        video = revised.with_suffix('.mp4')
        if seed != receipt['seed'] or sha(video) != receipt['video_sha256']:
            raise ValueError(f'VACE result identity differs for {kind} {cam}')
    for i, source in enumerate(meta['files']):
        original = input_rgb(source)
        if not expects_edit:
            result.append(original)
            continue
        with Image.open(revised/f'{i:02d}.png') as im:
            result.append(im.convert('RGB'))
        allowed=np.zeros((HEIGHT,WIDTH),dtype=bool)
        for actor in meta['projection_xyxy']:
            left,top,right,bottom=actor[i]
            if right>left:
                # The runner applies the upstream eight-pixel object and six-pixel union dilation.
                allowed[max(0,top-14):min(HEIGHT,bottom+14),max(0,left-14):min(WIDTH,right+14)]=True
        if not np.array_equal(np.asarray(original)[~allowed],np.asarray(result[-1])[~allowed]):
            raise ValueError(f'Pixels changed outside the edit region for {kind} {cam} {i}')
    return result, (revised.with_suffix('.json') if expects_edit else None)


def package(index_root, streams):
    cases=json.loads((TASK/'inputs/scenes.json').read_bytes())
    choices=TASK/'inputs/vace-selection.json'
    seeds=json.loads(choices.read_bytes()) if choices.exists() else {}
    camera_root=index_root/'pixels'; camera_root.mkdir(parents=True,exist_ok=True)
    index=[]; output=[]
    for case in cases:
        kind=case['event']['kind']
        key=f'synthetic-{kind}-{case["token"]}'
        scene=Scene(case['log'],case['index'])
        final=TASK/'data/scene'/kind
        calibrated={cam:json.loads((final/f'{cam}.json').read_text()) for cam in VIEWS}
        packet=camera_root/key; packet.mkdir(exist_ok=True)
        frame_index={i:{} for i in range(4)}
        view_records={}; processed={}
        for cam in VIEWS:
            meta=calibrated[cam]
            seed=seeds.get(f'{kind}-{cam}',42)
            images,receipt=frames_for(kind,cam,meta,seed)
            processed[cam]=images
            for local_index,i in enumerate(HISTORY_INDICES):
                image_path=packet/f'{cam}-{local_index}.png'
                images[i].save(image_path)
                k=np.asarray(meta['k']).ravel()
                extr=np.asarray(meta['lens_to_ego'])
                params=tuple(np.concatenate((k, extr[:3,:3].ravel(),extr[:3,3],meta['distortion'])))
                frame_index[local_index][cam]= (str(image_path.relative_to(camera_root)),params)
            actual=[meta['capture_us'][i] for i in HISTORY_INDICES]
            if max(actual)>case['t0_us']:
                raise ValueError('Future frame entered Edge input')
            view_records[cam]=dict(actual_us=actual, intrinsics=meta['k'], model_generated=receipt is not None,
                                   vace_receipt=str(receipt) if receipt else None, seed=seed if receipt else None)
        slot_records=[]
        for label, slot, cam in SLOTS:
            k=calibrated[cam]['k']
            crop=None
            if slot==6:
                left,top,w,h=telephoto_window(WIDTH,HEIGHT,k)
                crop=[left,top,w,h]
                transform=np.array([[WIDTH/w,0,-left*WIDTH/w],[0,HEIGHT/h,-top*HEIGHT/h],[0,0,1]])
                k=(transform@np.asarray(k)).tolist()
            slot_records.append(dict(name=label, id=slot, physical_camera=cam, intrinsics=k,
                                     crop_xywh=crop,
                                     history_indices=[0,1,2,2,3] if slot in (1,6) else [1,2,3]))
        if streams:
            gallery=TASK/'data/train/streams'/kind
            gallery.mkdir(parents=True,exist_ok=True)
            for label, slot, cam in SLOTS:
                frames=processed[cam]
                if slot==6:
                    frames=[telephoto(im,calibrated[cam]['k']) for im in frames]
                save_video(frames,gallery/f'{label}.mp4',codec='libx264')
        nav_history=scene.frames[scene.index-3:scene.index+1]
        xy=scene.local_xy([frame['ego2global_translation'][:2] for frame in nav_history]);
        headings=[angle_difference(heading(rotation(frame['ego2global_rotation'])),scene.yaw) for frame in nav_history]
        history=np.c_[xy,headings].astype('float32')
        command=int(np.argmax(scene.origin['driving_command']))
        labels=np.asarray(case['poses_local'],dtype='float32')
        seconds=np.asarray(case['pose_time_s'],dtype='float64')
        if labels.shape != (65,3) or not np.allclose(seconds, np.arange(65)*.1):
            raise ValueError('Missing full expert label')
        times=np.rint(seconds*1e6).astype('int64')
        dump(index_root/f'{key}.inputs.pkl',(str(camera_root),frame_index,{3:(history,command)}))
        dump(index_root/f'{key}.targets.pkl',{3:(times,labels)})
        row=[case['token'],key,3]
        index.append(row)
        output.append(dict(category=kind,sample_token=case['token'],source_log=case['log'],source_t0_us=case['t0_us'],
                           sample_index=row, views=view_records, slots=slot_records, labels=64,
                           input_image_count=22, history_times_s=[float(VIDEO_TIME[i]) for i in HISTORY_INDICES]))
        print('PACKAGED',kind,key,flush=True)
    save_json(index_root/'TRAIN.json',index)
    save_json(index_root/'manifest.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--streams',action='store_true')
    args=parser.parse_args()
    package(TASK/'data/train/index', args.streams)
