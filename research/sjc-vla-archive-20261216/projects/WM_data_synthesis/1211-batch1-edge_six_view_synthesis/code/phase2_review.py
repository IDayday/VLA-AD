"""Decode six-camera rollouts and compare actor geometry with logged RGB requests."""

import argparse
import asyncio
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import subprocess

import grpc
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from alpasim_grpc.v0.sensorsim_pb2_grpc import SensorsimServiceStub
from alpasim_utils.logs import async_read_pb_log


SLOTS=('camera_front_wide_120fov','camera_front_tele_30fov','camera_cross_left_120fov',
       'camera_cross_right_120fov','camera_rear_left_70fov','camera_rear_right_70fov')


def coordinates(pose):
    return np.array([pose.vec.x,pose.vec.y,pose.vec.z])


def footprint(pose,aabb):
    point=coordinates(pose)[:2]
    q=pose.quat
    yaw=np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    u=.5*aabb.size_x*np.array([np.cos(yaw),np.sin(yaw)])
    v=.5*aabb.size_y*np.array([-np.sin(yaw),np.cos(yaw)])
    return Polygon([point+u+v,point-u+v,point-u-v,point+u-v])


async def read_rollout(path, case):
    cameras=defaultdict(dict)
    objects={a['id'] for a in case['actors']}
    aliases={visual:a['id'] for a in case['actors'] for visual in a['visual_assets']}
    vehicle_steps=[]
    rendered=defaultdict(dict)
    definitions={}
    trials=[]
    poses_by_time={}
    handover=None
    plans=0
    async for entry in async_read_pb_log(str(path),raise_on_malformed=True):
        field=entry.WhichOneof('log_entry')
        if field=='rollout_metadata':
            m=entry.rollout_metadata
            definitions={a.actor_id:a.aabb for a in m.actor_definitions.actor_aabb}
            handover=int(m.session_metadata.render_start_timestamp_us)+int(m.force_gt_duration)
        elif field=='driver_camera_image':
            im=entry.driver_camera_image.camera_image
            cameras[im.logical_id][(im.frame_start_us,im.frame_end_us)]=im.image_bytes
        elif field=='actor_poses':
            snapshot=entry.actor_poses
            pp={a.actor_id:a.actor_pose for a in snapshot.actor_poses}
            poses_by_time[snapshot.timestamp_us]=pp
            if 'EGO' in pp:
                vehicle_steps.append([int(snapshot.timestamp_us),*coordinates(pp['EGO']).tolist()])
        elif field=='driver_return':
            plans+=bool(entry.driver_return.trajectory.poses)
        elif field=='batch_render_request':
            batch=entry.batch_render_request
            times=[]
            for item in batch.items:
                r=item.request
                stamps=(r.frame_start_us,r.frame_end_us)
                times.append(r.frame_end_us)
                rendered[item.camera_name][stamps]=[
                    (aliases[o.track_id],o.track_id,o.pose_pair) for o in r.dynamic_objects if o.track_id in aliases
                ]
            if times and len(times)==len(SLOTS) and max(times)>=case['takeover_us']:
                if len(trials)<6:
                    trials.append(batch)
    if handover is None or not objects<=definitions.keys() or not plans or len(cameras)!=6 or not vehicle_steps:
        raise ValueError(f'Missing actual actor definitions, RGB, or driver plans in {path}')

    gaps=[]
    for t,poses in poses_by_time.items():
        if t<handover or 'EGO' not in poses:
            continue
        ego=footprint(poses['EGO'],definitions['EGO'])
        for obj in sorted(objects & poses.keys()):
            actor=footprint(poses[obj],definitions[obj])
            gap=float(ego.distance(actor))
            gaps.append(dict(timestamp_us=t,track_id=obj,distance_m=gap,collision=bool(ego.intersects(actor))))
    if not gaps:
        raise ValueError('Objects never entered the logged collision state')
    for cam in SLOTS:
        if cam not in cameras or cam not in rendered:
            raise ValueError(f'Missing native camera stream {cam}')
    checking={cam:sum(bool(v) for v in by_time.values()) for cam,by_time in rendered.items()}
    actor_vis={cam:{obj:sum(any(o[0]==obj for o in v) for v in by_time.values()) for obj in objects}
               for cam,by_time in rendered.items()}
    expected={a['id']:np.asarray(a['world_xyz']) for a in case['actors']}
    times=np.asarray(case['world_time_us'])
    discrepancies=[]
    phase_by_time=defaultdict(set)
    for by_time in rendered.values():
        for (start,end), tracks in by_time.items():
            for logical,visual,pose_pair in tracks:
                for stamp,pose in ((start,pose_pair.start_pose),(end,pose_pair.end_pose)):
                    design=[np.interp(stamp,times,col) for col in expected[logical].T]
                    discrepancies.append(float(np.linalg.norm(coordinates(pose)-design)))
                if '__p' in visual:
                    phase_by_time[round((end-case['takeover_us'])/100000),logical].add(visual)
    if not discrepancies or any(not count for count in checking.values()):
        raise ValueError('Edited actors were omitted from the native camera requests')
    return dict(cameras=cameras,rendered=rendered,trial_batches=trials,
                geometry=gaps,camera_actor_requests=actor_vis,trajectory=vehicle_steps,
                handover_us=handover,driver_plans=plans,request_counts=checking,
                max_render_pose_error_m=max(discrepancies),
                inconsistent_gait_ticks=sum(len(p)>1 for p in phase_by_time.values()))


def videos_and_sheet(data, output):
    output.mkdir(parents=True,exist_ok=True)
    handover=data['handover_us']
    frames=data['cameras']
    times=[-.3,.75,2.55,5.8]
    tile_w,tile_h=216,124
    board=Image.new('RGB',(len(times)*tile_w,len(SLOTS)*(tile_h+22)),'#13242d')
    draw=ImageDraw.Draw(board)
    for j,name in enumerate(SLOTS):
        captures=sorted(frames[name].items())
        rgb=b''.join(im for _,im in captures)
        target=output/f'{name}.mp4'
        cmd=['ffmpeg','-v','error','-y','-threads','1','-f','image2pipe','-framerate','10',
             '-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p',str(target)]
        subprocess.run(cmd,input=rgb,check=True)
        for i,time in enumerate(times):
            stamp,jpeg=min(captures,key=lambda item:abs(item[0][1]-handover-time*1e6))
            with Image.open(BytesIO(jpeg)) as im:
                pic=im.convert('RGB').resize((tile_w,tile_h),Image.Resampling.LANCZOS)
            left,top=i*tile_w,j*(tile_h+22)
            label=' '.join(name.split('_')[1:3])
            draw.text((left+5,top+4),f"{label} {(stamp[1]-handover)/1e6:+.2f}s",
                      fill='white')
            board.paste(pic,(left,top+22))
    board.save(output/'six-camera-review.jpg',quality=91)


async def before_after(case, run, renderer):
    """Render a captured request again at the same camera poses after restoring the scene."""
    rollouts=json.loads((run/'rollouts.json').read_text())
    data=await read_rollout(Path(next(iter(rollouts.values()))['directory'])/'rollout.asl',case)
    matches=[batch for batch in data['trial_batches'] if all(
        (row.request.frame_start_us,row.request.frame_end_us) in data['cameras'][row.camera_name]
        for row in batch.items)]
    if not matches:
        raise ValueError('No simultaneous six-camera pose available for matched comparison')
    batch=matches[0]
    inserted={key for actor in case['actors'] for key in [actor['id'],*actor['visual_assets']]}
    for row in batch.items:
        keep=[o for o in row.request.dynamic_objects if o.track_id not in inserted]
        del row.request.dynamic_objects[:]
        row.request.dynamic_objects.extend(keep)
    opts=(('grpc.enable_http_proxy',0),('grpc.max_receive_message_length',64<<20),
          ('grpc.max_send_message_length',64<<20))
    async with grpc.aio.insecure_channel(renderer,options=opts) as channel:
        response=await SensorsimServiceStub(channel).batch_render_rgb(batch,timeout=300)
    result={row.camera_name:row.result.image_bytes for row in response.items if row.success}
    if set(result)!=set(SLOTS) or any(not image for image in result.values()):
        raise ValueError('Matched original render did not return all six RGB images')
    board=Image.new('RGB',(824,6*252),'#11222b')
    d=ImageDraw.Draw(board)
    for j,cam in enumerate(SLOTS):
        req=next(item.request for item in batch.items if item.camera_name==cam)
        actual=data['cameras'][cam][req.frame_start_us,req.frame_end_us]
        for i,buf in enumerate((result[cam],actual)):
            with Image.open(BytesIO(buf)) as im:
                tile=im.convert('RGB').resize((412,232),Image.Resampling.LANCZOS)
            d.text((i*412+10,j*252+5),f"{cam} / {'original' if i==0 else 'edited'}",fill='white')
            board.paste(tile,(i*412,j*252+20))
    board.save(run/'matched-original-edited.jpg',quality=91)


async def export(case, run, destination):
    rollouts=json.loads((run/'rollouts.json').read_text())
    report={}
    for mode,row in rollouts.items():
        data=await read_rollout(Path(row['directory'])/'rollout.asl',case)
        folder=destination/mode
        videos_and_sheet(data,folder)
        gaps=data['geometry']
        reading=dict(mode=mode,handover_us=data['handover_us'], plans=data['driver_plans'],
                     frames={name:len(frames) for name,frames in data['cameras'].items()},
                     actor_registered_in_camera_requests=data['camera_actor_requests'],
                     max_render_pose_error_m=data['max_render_pose_error_m'],
                     inconsistent_gait_ticks=data['inconsistent_gait_ticks'],
                     minimum_distance_m=min(g['distance_m'] for g in gaps),
                     collision_steps=sum(g['collision'] for g in gaps),
                     ego_aabb_center_world=data['trajectory'],actors_and_clearance=gaps)
        (folder/'validation.json').write_text(json.dumps(reading,indent=2)+'\n')
        report[mode]=reading
        print(mode, reading['frames'], reading['minimum_distance_m'], reading['collision_steps'],flush=True)
    (destination/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('scene',type=Path)
    cli.add_argument('run',type=Path)
    cli.add_argument('destination',type=Path)
    args=cli.parse_args()
    asyncio.run(export(json.loads(args.scene.read_text()),args.run,args.destination))
