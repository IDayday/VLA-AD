"""Bind the extra nuScenes reconstruction to its actual original camera and pose log."""

from pathlib import Path
import hashlib
import json
import pickle

import numpy as np
import orjson
from scipy.spatial.transform import Rotation


TASK=Path(__file__).resolve().parents[2]
HOME=TASK/'runtime/edge-external/hug-scene-0010'
RAW=Path('/mnt/data/nuscene')
TABLES=RAW/'v1.0-trainval'
DATA=Path('/mnt/data/hugsim')
SCENE=DATA/'scenes/nuscenes/scene-0010'
UP=TASK.parents[1]/'ReCogDrive/1104-hugsim_core_workflow_evaluation/vendor/HUGSIM-62c690d39fd90020e68a196bd8bcc1c4d4191f2e'
KEY='scene-0010'


def read(path):
    return orjson.loads(path.read_bytes())


def signed(path):
    with path.open('rb') as data:
        return {'path':str(path),'sha256':hashlib.file_digest(data,'sha256').hexdigest()}


def once(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        if read(path)!=value:
            raise ValueError('Immutable reconstruction audit changed: '+str(path))
    else:
        temporary=path.with_suffix('.pending')
        temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
        temporary.replace(path)


def records(path,keys,field):
    heading=b'"'+field.encode()+b'": '
    encoded={key.encode() for key in keys}
    matching=False
    row=[]
    with path.open('rb') as file:
        for line in file:
            if line in (b'{\n',b'{\r\n'):
                row=[line]
                matching=False
            elif row:
                row.append(line)
                if line.startswith(heading):
                    matching=line[len(heading):].strip(b' ",\r\n') in encoded
                if line in (b'},\n',b'}\n',b'},\r\n',b'}\r\n'):
                    if matching:
                        yield orjson.loads(b''.join(row).rstrip(b',\r\n'))
                    row=[]


def pose(value):
    w,x,y,z=value['rotation']
    T=np.eye(4)
    T[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix()
    T[:3,3]=value['translation']
    return T


def scan():
    source=next(s for s in read(TABLES/'scene.json') if s['name']==KEY)
    log=next(s for s in read(TABLES/'log.json') if s['token']==source['log_token'])
    samples={r['token']:r['timestamp'] for r in read(TABLES/'sample.json') if r['scene_token']==source['token']}
    if len(samples)!=40:
        raise ValueError('Unexpected raw scene key sample count')
    pulled=HOME/'scene-0010-source-table-subset.json'
    if pulled.is_file():
        observed=read(pulled)
        observations,ego=observed['observations'],observed['ego']
    else:
        observations=[r for r in records(TABLES/'sample_data.json',samples,'sample_token') if '/CAM_' in r['filename']]
        ego={r['token']:r for r in records(TABLES/'ego_pose.json', {r['ego_pose_token'] for r in observations}, 'token')}
        once(pulled,{'observations':observations,'ego':ego})
    calibration={r['token']:r for r in read(TABLES/'calibrated_sensor.json')}
    if len(observations)<1080 or len(ego)!=len({r['ego_pose_token'] for r in observations}):
        raise ValueError('Incomplete original synchronized camera and pose lookup')
    m=read(SCENE/'meta_data.json')
    origin=np.asarray(m['inv_pose'])
    front='CAM_FRONT'
    cameras={cam:[] for cam in sorted({Path(r['rgb_path']).parts[-2] for r in m['frames']})}
    for row in observations:
        cam=Path(row['filename']).parts[1]
        cameras[cam].append(row)
    first_scene=min(samples.values())
    front_origin=min(cameras[front],key=lambda row:np.linalg.norm((origin@pose(ego[row['ego_pose_token']])@
                pose(calibration[row['calibrated_sensor_token']]))-np.eye(4)))
    origin_error=float(np.max(np.abs(origin@pose(ego[front_origin['ego_pose_token']])@
                        pose(calibration[front_origin['calibrated_sensor_token']])-np.eye(4))))
    print('Raw front origin candidate:',front_origin['filename'],'sample first:',first_scene,'matrix error:',origin_error,flush=True)
    if abs(front_origin['timestamp']-first_scene)>100_000 or origin_error>1.:
        raise ValueError('The reconstruction origin does not match this scene recording')
    initial_time=int(first_scene)
    front_rows=[r for r in m['frames'] if '/' + front + '/' in r['rgb_path']]
    aligned={}
    aligned_geometry={}
    for cam,camera_observations in cameras.items():
        camera_observations.sort(key=lambda row:row['timestamp'])
        column=[r for r in m['frames'] if '/'+cam+'/' in r['rgb_path']]
        if len(column)!=180:
            raise ValueError('Unexpected reconstructed six-camera route length')
        raw_times=np.array([r['timestamp'] for r in camera_observations])
        raw_poses=np.array([origin@pose(ego[r['ego_pose_token']])@pose(calibration[r['calibrated_sensor_token']])
                           for r in camera_observations])
        mapping=[]
        picked=[]
        for r in column:
            stamp=r['timestamp']
            want=np.asarray(r['camtoworld'])
            gaps=np.abs(raw_times-(initial_time+1e6*stamp))
            allowed=np.flatnonzero(gaps<=160_000)
            if not len(allowed):
                raise ValueError('No nearby original exposure for reconstructed camera '+cam)
            k=int(allowed[np.argmin(gaps[allowed])])
            picked.append(k)
            entry=camera_observations[k]
            image=RAW/entry['filename']
            if not image.is_file():
                raise ValueError('Original recorded image missing: '+str(image))
            mapping.append({'native_image':str(image),'size':image.stat().st_size,'sample_data_token':entry['token'],
                            'timestamp_us':int(entry['timestamp']),'reconstruction_seconds':float(stamp),
                            'absolute_clock_difference_us':float(gaps[k]),
                            'error_matrix_max':float(np.max(np.abs(raw_poses[k]-want)))})
        aligned[cam]=mapping
        aligned_geometry[cam]=(raw_poses[picked,:3,3],np.asarray([r['camtoworld'] for r in column])[:,:3,3])
    with (SCENE/'ground_param.pkl').open('rb') as raw:
        ground,height,command=pickle.load(raw)
    if not np.array_equal(ground,np.asarray([item['camtoworld'] for item in front_rows])):
        raise ValueError('The actual reconstructed front sensor and route changed')
    duration=float(front_rows[-1]['timestamp'])
    time_steps=int(np.floor(duration/.25))
    can_pose=RAW/'can_bus/scene-0010_pose.json'
    can=min(read(can_pose),key=lambda r:abs(r['utime']-initial_time))
    if abs(can['utime']-initial_time)>30_000:
        raise ValueError('Missing original forward speed at the exact reconstruction start')
    rotation_rate=-can['rotation_rate'][2]
    steering=float(np.arctan(2.7*rotation_rate/can['vel'][0]))
    if abs(steering)>np.deg2rad(15):
        raise ValueError('Recorded start cannot be represented with the standard simulator limits')
    actors={}
    for token,verts in m['verts'].items():
        present=[i for i,row in enumerate(front_rows) if token in row['dynamics']]
        if present!=list(range(present[0],present[-1]+1)):
            raise ValueError('Recorded object visibility has a gap')
        actors[token]={'first_sample':present[0],'last_sample':present[-1], 'width_length_height':np.ptp(verts,axis=0).tolist(),
                       'gaussian':signed(SCENE/f'dynamic_{token}.pth')}
    source_xyz,recon_xyz=aligned_geometry[front]
    source_center,recon_center=source_xyz.mean(0),recon_xyz.mean(0)
    u,_,vt=np.linalg.svd((source_xyz-source_center).T@(recon_xyz-recon_center))
    axis=np.eye(3)
    axis[-1,-1]=np.linalg.det(u@vt)
    rigid=u@axis@vt
    camera_errors={name:{'matches':len(rows),'unique_original_images':len({r['native_image'] for r in rows}),
                         'maximum_clock_difference_us':max(r['absolute_clock_difference_us'] for r in rows),
                         'p95_raw_position_error_after_one_front_alignment_m':float(np.quantile(np.linalg.norm(
                            (aligned_geometry[name][0]-source_center)@rigid+recon_center-aligned_geometry[name][1],axis=1),.95)),
                         'maximum_raw_pose_element_difference':max(r['error_matrix_max'] for r in rows)} for name,rows in aligned.items()}
    once(HOME/'raw-camera-index.json',aligned)
    raw_safety={'first_front_camera_matrix_max_absolute_difference':origin_error,
                'front_recorded_route_p95_residual_m':camera_errors[front]['p95_raw_position_error_after_one_front_alignment_m'],
                'every_reconstructed_timestamp_has_an_existing_original_exposure_neighbor':True,
                'individual_raw_image_identity_reconstructed_only_up_to_nearest_original_timestamp':True}
    out={'name':KEY,'raw_scene':source,'raw_log':log,'source_camera_index':signed(HOME/'raw-camera-index.json'),
         'raw_camera_geometry':camera_errors,'camera_exactness':raw_safety,'initial_timestamp_us':initial_time,
         'recorded_drive_seconds':duration,'usable_physics_steps_4hz':time_steps,'received_can_state':can,
         'native_sim_start_speed_ms':float(can['vel'][0]),'native_sim_start_steer_rad_from_signed_yaw_rate':steering,
         'ego_ground_route_length_m':float(np.linalg.norm(np.diff(ground[:,[0,2],3],axis=0),axis=1).sum()),
         'ground_height':float(height),'ground_route_commands':len(command),'recorded_dynamic_actors':actors,
         'source_artifacts':[signed(p) for p in (SCENE/'cfg.yaml',SCENE/'meta_data.json',SCENE/'ground_param.pkl',
                RAW/'maps/expansion/singapore-onenorth.json',can_pose,RAW/'can_bus/scene-0010_route.json',DATA/'configs/nuscenes_base.yaml',
                DATA/'metadata/archives/nuscenes_scene-0010.json',UP/'configs/sim/kinematic.yaml',
                UP/'configs/sim/nuscenes_camera.yaml',UP/'data/nusc/load.py',UP/'closed_loop.py')],
         'a_reconstruction_audit_only_no_model_results':True}
    once(HOME/'recorded-scene-audit.json',out)
    print(camera_errors,raw_safety,'recorded start:',initial_time,can['vel'][0],steering,flush=True)


if __name__=='__main__':
    scan()
