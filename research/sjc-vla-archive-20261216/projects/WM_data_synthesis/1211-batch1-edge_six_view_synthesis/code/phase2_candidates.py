"""Find NuRec driving windows where fixed world actors create a reproducible conflict."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
import zipfile

import numpy as np
import shapely
from scipy.spatial.transform import Rotation

from geometry import TASK, rectangle, save_json


TEAM = Path('/mnt/data/alpasim/0.197.0-ppu22')
USDZ = Path('/mnt/data/alpasim/datasets/NuRec-26.01/all-usdzs')
TIMES = np.arange(-30, 90) / 10
CLASSES = ('R-3', 'R-4', 'I-3')


def world_poses(spec, elapsed):
    cross_time = spec.get('cross_time_s', 0.0)
    movement = spec['speed_mps']
    y = np.clip(movement*(elapsed-cross_time), -3.5, 3.5) if movement else np.full_like(elapsed,spec['y'])
    return np.column_stack((np.full_like(elapsed,spec['x']), y, np.full_like(elapsed,spec['yaw'])))


def make_event(kind, distance):
    if kind == 'R-3':
        return [dict(id='wm_robot', asset='robot1_fwd.ply', label='pedestrian', x=distance,
                     speed_mps=1.32, cross_time_s=2.65, y=0., yaw=np.pi/2, size=[.78,.66,.62])]
    if kind == 'R-4':
        return [dict(id='wm_dog', asset='animal_3.ply', label='animal', x=distance,
                     speed_mps=1.10, cross_time_s=2.65, y=0., yaw=np.pi/2, size=[1.03,.45,.69],
                     gait='hb_animal_dog_p5')]
    return [
        dict(id='wm_blue_car', asset='car_1.ply', label='automobile', x=distance, y=-.27,
             speed_mps=0., yaw=.24, size=[4.4,1.83,1.48]),
        dict(id='wm_second_car', asset='car_2.ply', label='automobile', x=distance+5.4,y=.25,
             speed_mps=0., yaw=-.22, size=[4.5,1.88,1.62]),
    ]


def load(path):
    with zipfile.ZipFile(path) as archive:
        rig = json.loads(archive.read('rig_trajectories.json'))['rig_trajectories'][0]
        tracks = next(iter(json.loads(archive.read('sequence_tracks.json')).values()))
        mapped = 'map.xodr' in archive.namelist() or 'map.parquet' in archive.namelist()
        has_mesh = 'mesh_ground.ply' in archive.namelist()
    return rig,tracks,mapped,has_mesh


def background(tracks, nominal, origin, basis):
    output=[]
    data=tracks['tracks_data']
    dims=tracks['cuboidtracks_data']['cuboids_dims']
    for i, (times, poses) in enumerate(zip(data['tracks_timestamps_us'],data['tracks_poses'],strict=True)):
        t=np.asarray(times)
        poses=np.asarray(poses)
        if len(t)<2 or t[-1]<nominal[0] or t[0]>nominal[-1]:
            continue
        local=(poses[:,:2]-origin[:2])@basis
        if not np.any((local[:,0]>4)&(local[:,0]<37)&(abs(local[:,1])<7)):
            continue
        angles=Rotation.from_quat(poses[:,3:]).as_matrix()[:,:2,0] @ basis
        yaw=np.unwrap(np.arctan2(angles[:,1],angles[:,0]))
        keep=(nominal>=t[0])&(nominal<=t[-1])
        local=np.c_[np.interp(nominal,t,local[:,0]),np.interp(nominal,t,local[:,1]),np.interp(nominal,t,yaw)]
        l,w,_=dims[i]
        output.append((keep,[rectangle(row[:2],l,w,row[2]) for row in local[keep]]))
    return output


def safe_background(actors, existing):
    for actor in actors:
        footprints=np.array([rectangle(np.array([x,y]),*actor['size'][:2],yaw)
                             for x,y,yaw in world_poses(actor,TIMES)])
        for valid,boxes in existing:
            if np.any(shapely.distance(footprints[valid],boxes)<.18):
                return False
    return True


def shortlist(rows, per_kind):
    output={k:[] for k in CLASSES}
    for row in rows:
        path=USDZ/f'{row["uuid"]}.usdz'
        if not path.is_file() or path.stat().st_size!=int(row['bytes']):
            continue
        try:
            rig,tracks,mapped,mesh=load(path)
        except (KeyError,ValueError,zipfile.BadZipFile):
            continue
        if not mesh or len(rig['cameras_frame_timestamps_us'])<6:
            continue
        t=np.asarray(rig['T_rig_world_timestamps_us'],dtype='int64')
        matrices=np.asarray(rig['T_rig_worlds'])
        pos=matrices[:,:3,3]
        for i in range(34,len(t)-90,6):
            nominal=t[i]+np.rint(TIMES*1e6).astype('int64')
            if nominal[0]<t[0] or nominal[-1]>t[-1]:
                continue
            basis=matrices[i,:2,:2]
            yaw=float(np.arctan2(basis[1,0],basis[0,0]))
            basis=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            relative=(pos[:,:2]-pos[i,:2])@basis
            local=np.c_[np.interp(nominal,t,relative[:,0]),np.interp(nominal,t,relative[:,1])]
            closest=(TIMES>=0)&(TIMES<=4.4)
            v=float((local[34,0]-local[30,0])/.4)
            if not 3.4<v<7.9 or abs(local[74,1])>1.15 or np.max(abs(local[closest,1]))>1.25:
                continue
            if local[76,0]<13 or np.max(abs(np.diff(local[closest,1])))>.2:
                continue
            route_x=local[30:,0]
            route_z=np.interp(nominal[30:],t,pos[:,2])
            order=np.argsort(route_x)
            existing=background(tracks,nominal,pos[i],basis)
            for kind in CLASSES:
                if len(output[kind])>=per_kind or (kind=='I-3' and not mapped):
                    continue
                if any(case['uuid']==row['uuid'] for case in output[kind]):
                    continue
                d=float(local[56,0]+2.9) if kind!='I-3' else max(13.,v*2.55+3.2)
                if d<8 or d>27 or (kind=='I-3' and local[-1,0]<d+8):
                    continue
                actors=make_event(kind,d)
                if not safe_background(actors,existing):
                    continue
                for obj in actors:
                    local_poses=world_poses(obj,TIMES)
                    xy=local_poses[:,:2]@basis.T+pos[i,:2]
                    ground=float(np.interp(obj['x'],route_x[order],route_z[order]))
                    obj.update(world_xyz=np.c_[xy,np.full(len(xy),ground+obj['size'][2]/2)].tolist(),
                               world_yaw=(local_poses[:,2]+yaw).tolist())
                output[kind].append(dict(category=kind,**row,scene_path=str(path),takeover_us=int(t[i]),
                                    world_time_us=nominal.tolist(),takeover_speed_mps=v,ego_origin=pos[i].tolist(),
                                    road_yaw=yaw,actor_distance_m=d,mapped=mapped,actors=actors,
                                    usage='eval875 source for closed-loop edit verification'))
                print(kind,row['clip_id'],round(v,2),round(d,2),int(t[i]), flush=True)
        if all(len(a)>=per_kind for a in output.values()):
            break
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--budget',type=int,default=100)
    parser.add_argument('--per-kind',type=int,default=8)
    args=parser.parse_args()
    with (TEAM/'public/manifests/nurec-26.01-eval875.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    Random(12112).shuffle(rows)
    candidates=shortlist(rows[:args.budget],args.per_kind)
    save_json(TASK/'work/phase2-nurec/candidates.json',candidates)
    print({k:len(v) for k,v in candidates.items()})


if __name__=='__main__':
    main()
