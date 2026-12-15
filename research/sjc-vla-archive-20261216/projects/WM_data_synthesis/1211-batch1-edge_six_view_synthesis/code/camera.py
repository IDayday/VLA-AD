"""Build per-camera RGB, calibrated actor masks, and independently auditable history."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from geometry import TASK, VIEWS, VIDEO_TIME, Scene, actor_pose, read_db, rotation, save_json, source_paths


WIDTH, HEIGHT = 832, 480
HISTORY_INDICES = (44, 48, 52, 56)
REFERENCE_SOURCE = Path('/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output')


def sha(path):
    with Path(path).open('rb') as reader:
        return hashlib.file_digest(reader,'sha256').hexdigest()


def reference_files():
    output = TASK/'inputs/references'
    original = output/'robot-source.jpg'
    robot = output/'robot.png'
    with Image.open(original) as im:
        # CC0 original, crop to the body and wheels, excluding unrelated background.
        im.crop((2245, 1475, 3080, 2110)).convert('RGB').save(robot)
    record = {'robot':dict(path=str(robot), upstream='https://commons.wikimedia.org/wiki/File:Starship_Technologies_delivery_robot.jpg',
                        source_sha256=sha(original), license='CC0 1.0', author='Ohpuu')}
    relatives = {'dog':'vace_ego_dynamic_projected32_step1500_480p_20261204/references/dog.png',
                 'car_1':'vace_object_edit_57f_240p/reviews/dynamic_vehicle_bbox_refs_3/references/01_blue_beetle.jpg',
                 'car_2':'vace_object_edit_57f_240p/reviews/dynamic_vehicle_bbox_refs_3/references/02_orange_pickup.png'}
    for key, relative in relatives.items():
        origin = REFERENCE_SOURCE/relative
        dest = output/(key+origin.suffix)
        shutil.copyfile(origin,dest)
        record[key]=dict(path=str(dest), upstream=str(origin), use='Existing internal reference asset')
    for item in record.values():
        item['sha256'] = sha(item['path'])
    save_json(output/'manifest.json',record)
    return record


@lru_cache(maxsize=32)
def image_shape(filename):
    with Image.open(filename) as im:
        return im.size


def camera_windows(scene, paths):
    databases, directories = paths
    db_path=databases[scene.log]
    camera_root=directories[scene.log]
    t0=scene.time_us
    times = t0 + (VIDEO_TIME * 1e6).astype('int64')
    frame = scene.origin
    lidar_to_ego = np.asarray(frame['lidar2ego'],dtype=float)
    details = {}
    with read_db(db_path) as db:
        for camera in VIEWS:
            query = '''SELECT i.timestamp,i.filename_jpg,e.x,e.y,e.z,e.qw,e.qx,e.qy,e.qz
                       FROM image i JOIN camera c ON i.camera_token=c.token
                       JOIN ego_pose e ON i.ego_pose_token=e.token
                       WHERE c.channel=? AND i.timestamp BETWEEN ? AND ? ORDER BY i.timestamp'''
            rows = db.execute(query,(camera,int(times[0])-125000,int(times[-1])+55000)).fetchall()
            if not rows:
                raise ValueError(f'Camera missing: {camera}')
            ts = np.array([r[0] for r in rows]); ix = np.searchsorted(ts,times,side='right')-1
            previous = ts[ix.clip(0)]
            if np.min(ix) < 0 or np.max(times-previous) > 112000 or len(set(ix)) < 54:
                raise ValueError(f'Source exposures do not cover 57 causal frames: {camera}')
            chosen = [rows[i] for i in ix]
            filenames = [camera_root / Path(row[1]).relative_to(scene.log) for row in chosen]
            if any(not p.is_file() for p in filenames):
                raise FileNotFoundError(f'Raw camera frame missing {camera}')
            raw_width, raw_height = image_shape(filenames[-1])
            c = frame['cams'][camera]
            camera_to_lidar = np.eye(4)
            camera_to_lidar[:3,:3]=np.asarray(c['sensor2lidar_rotation'])
            camera_to_lidar[:3,3]=np.asarray(c['sensor2lidar_translation'])
            camera_to_ego = lidar_to_ego @ camera_to_lidar
            transforms = []
            for row in chosen:
                ego_to_world = np.eye(4)
                ego_to_world[:3,:3] = rotation(row[5:9]); ego_to_world[:3,3] = row[2:5]
                transforms.append(ego_to_world @ camera_to_ego)
            k = np.diag([WIDTH/raw_width, HEIGHT/raw_height, 1]) @ np.asarray(c['cam_intrinsic'],dtype=float)
            details[camera] = dict(files=filenames, capture_us=previous, time_us=times, transforms=np.asarray(transforms),
                                   distortion=np.asarray(c['distortion'],dtype=float), k=k,
                                   lens_to_ego=camera_to_ego, raw_shape=[raw_width,raw_height])
    return details


def actor_corners(scene, spec, seconds):
    poses=actor_pose(spec,seconds)
    world_xy=scene.world_xy(poses[:,:2]); yaws=poses[:,2]+scene.yaw
    length,width,height=spec['size']
    source=scene.frames[scene.index:scene.index+15]
    source_points=np.asarray([f['ego2global_translation'] for f in source]); key=scene.local_xy(source_points[:,:2])[:,0]
    pos,ids=np.unique(key,return_index=True)
    zo = np.interp(poses[:,0],pos,source_points[ids,2]) - .09
    offsets=np.array([[x,y,z] for x in (-length/2,length/2) for y in (-width/2,width/2) for z in (0,height)])
    corners=[]
    for (x,y),z,yaw in zip(world_xy,zo,yaws,strict=True):
        c,s=np.cos(yaw),np.sin(yaw)
        points=offsets @ np.array([[c,s,0],[-s,c,0],[0,0,1]]) + np.array([x,y,z])
        corners.append(points)
    return np.asarray(corners)


def regions_for_case(scene, views, actors):
    regions={}
    for name, view in views.items():
        edges=np.float64([[0,0],[WIDTH,0],[0,HEIGHT],[WIDTH,HEIGHT]])
        rays=cv2.undistortPoints(edges,view['k'],view['distortion'])[:,0]
        max_radius=float(np.linalg.norm(rays,axis=1).max()+.12)
        boxes=[]
        for actor in actors:
            projected=[]
            for corners, transform in zip(actor_corners(scene, actor, (view['capture_us']-scene.time_us)/1e6),view['transforms'],strict=True):
                camera = (corners-transform[:3,3]) @ transform[:3,:3]
                pixels = np.zeros(4,dtype=int)
                if np.min(camera[:,2]) > .4:
                    radius=np.linalg.norm(camera[:,:2]/camera[:,2,None],axis=1)
                    if min(radius) <= max_radius:
                        # Brown distortion folds distant rays back into the frame. Keep
                        # projection on the calibrated branch, including image-edge crops.
                        camera[:,:2] *= np.minimum(1,max_radius/np.maximum(radius,1e-9))[:,None]
                        points = cv2.projectPoints(camera,np.zeros(3),np.zeros(3),view['k'],view['distortion'])[0][:,0]
                        lo, hi = np.floor(points.min(0)),np.ceil(points.max(0))
                        left,top = np.clip(lo,[0,0],[WIDTH,HEIGHT]).astype(int)
                        right,bottom = np.clip(hi,[0,0],[WIDTH,HEIGHT]).astype(int)
                        if right-left >= 7 and bottom-top >= 8:
                            pixels = np.array([left,top,right,bottom])
                projected.append(pixels)
            boxes.append(projected)
        regions[name] = np.array(boxes).tolist()
    return regions


def input_rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB').resize((WIDTH,HEIGHT), Image.Resampling.BICUBIC)


def save_video(frames, path, codec='ffv1'):
    command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
               '-r','8','-i','-','-an','-threads','2','-c:v',codec]
    if codec == 'libx264':
        command += ['-pix_fmt','yuv420p','-crf','18']
    subprocess.run(command+[str(path)],check=True,input=b''.join(np.asarray(im).tobytes() for im in frames))


CAPTIONS = {
    'robot':'One small white autonomous sidewalk delivery robot with a black lower chassis and six black wheels, rolling across the marked crosswalk. The wheels stay on the asphalt, the body remains low and compact.',
    'dog':'One medium-sized golden retriever, a gold coat and natural animal proportions, trotting across the roadway. All four paws move naturally and stay on the ground as it crosses.',
    'car_1':'One small dark blue round compact car, stationary across the near travel lane at a slight angle. Its wheels stay on the asphalt.',
    'car_2':'One orange utility pickup truck, stationary at a slight angle ahead of the blue car, occupying the same lane. Its wheels stay on the asphalt.',
}


def prepare_all(scenes_path, path):
    scenes=json.loads(scenes_path.read_bytes())
    references=reference_files()
    paths=source_paths()
    manifest=[]
    for case in scenes:
        scene=Scene(case['log'],case['index'])
        kind=case['event']['kind']
        dest=TASK/'data/scene'/kind
        dest.mkdir(parents=True,exist_ok=True)
        views = camera_windows(scene,paths)
        boxes = regions_for_case(scene,views,case['actors'])
        visual_audits={}
        for camera in VIEWS:
            frames = [input_rgb(p) for p in views[camera]['files']]
            source=dest/f'{camera}.mkv'; save_video(frames,source)
            calibrated=views[camera]; metadata={k:np.asarray(calibrated[k]).tolist() for k in ('capture_us','time_us','k','distortion','transforms','raw_shape','lens_to_ego')}
            metadata['files']=[str(p) for p in calibrated['files']]
            metadata['projection_xyxy']=boxes[camera]
            objects=[]; details=[]
            for actor, bb in zip(case['actors'],boxes[camera],strict=True):
                mask=np.zeros((57,HEIGHT,WIDTH),dtype=bool)
                for i,(left,top,right,bottom) in enumerate(bb):
                    if right>left and bottom>top:
                        mask[i,top:bottom,left:right]=True
                valid=np.any(mask,axis=(1,2))
                if not valid.any():
                    details.append(dict(track_id=actor['id'],frames=0,history=0)); continue
                npz=dest/f'{camera}-{actor["id"]}.npz'
                track=f'{kind}-{actor["id"]}'
                np.savez_compressed(npz,track_id=track,valid=valid,shape=mask.shape,packed=np.packbits(mask,axis=-1))
                ref=references[actor['ref']]
                objects.append(dict(track_id=track,category=actor['category'],mask={'path':str(npz)},
                                    reference_path=ref['path'],reference_sha256=ref['sha256'],caption=CAPTIONS[actor['ref']]))
                details.append(dict(track_id=actor['id'],frames=int(valid.sum()),history=int(valid[list(HISTORY_INDICES)].sum())))
            metadata['actors']=details
            save_json(dest/f'{camera}.json',metadata)
            visual_audits[camera]=details
            sheet=Image.new('RGB',(WIDTH,HEIGHT))
            for q, index in enumerate(HISTORY_INDICES):
                panel=frames[index].copy()
                draw=ImageDraw.Draw(panel)
                for bb in boxes[camera]:
                    x,y,r,b=bb[index]
                    if r>x and b>y:
                        draw.rectangle((x,y,r,b),outline=(255,60,30),width=3)
                draw.text((10,10),f'{kind} {camera} {VIDEO_TIME[index]:.2f}s',fill='white',stroke_width=2,stroke_fill='black')
                sheet.paste(panel.resize((WIDTH//2,HEIGHT//2)),((q%2)*WIDTH//2,(q//2)*HEIGHT//2))
            sheet.save(dest/f'{camera}-projection.jpg')
            if objects:
                manifest.append(dict(sample_id=f'{kind}-{camera}',clip_id=case['token'],video=str(source),
                                     width=WIDTH,height=HEIGHT,num_frames=57,fps=8,objects=objects,
                                     global_caption='A realistic camera mounted on a moving car in daylight. Preserve the recorded road geometry, lane markings, buildings and traffic. The inserted objects occupy their marked regions.'))
        save_json(dest/'projection.json',visual_audits)
        actors_world = []
        for actor in case['actors']:
            times=np.arange(-70,75)*.1
            poses=actor_pose(actor,times)
            world=np.c_[scene.world_xy(poses[:,:2]),poses[:,2]+scene.yaw]
            actors_world.append(dict(actor,seconds=times.tolist(), poses_world=world.tolist(),
                                     corners_world=actor_corners(scene,actor,times).tolist()))
        save_json(dest/'actors.json',dict(decision_token=case['token'],t0_us=scene.time_us,actors=actors_world))
    # An atomic publication is the GPU process's start signal.
    temporary=path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in manifest))
    temporary.replace(path)
    print('READY', [row['sample_id'] for row in manifest],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenes',type=Path,default=TASK/'inputs/scenes.json')
    parser.add_argument('--manifest',type=Path,default=TASK/'inputs/vace.jsonl')
    args=parser.parse_args()
    prepare_all(args.scenes,args.manifest)
