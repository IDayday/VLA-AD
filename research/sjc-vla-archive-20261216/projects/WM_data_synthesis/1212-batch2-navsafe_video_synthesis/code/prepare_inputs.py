"""Write camera conditions only where the approved actor geometry lands in view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, flock
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import camera
from event_motion import actor_pose
from geometry import Scene, VIEWS, save_json
from raw_sources import source_paths


TASK = Path(__file__).resolve().parents[1]
BATCH1 = TASK.parent / '1211-batch1-edge_six_view_synthesis'
SHARED = Path('/mnt/data_and_weight/WM_Group/taoweirun_workspace/Output')
ASSETS = SHARED / 'vace_ego_dynamic_projected32_step1500_480p_20261204/references'
VEHICLES = SHARED / 'vace_object_edit_57f_240p/reviews/dynamic_vehicle_bbox_refs_3/references'
REFERENCE_FILES = {
    'robot': (BATCH1/'inputs/references/robot.png', 'small white wheeled sidewalk delivery robot'),
    'coco_robot': (TASK/'inputs/references/coco-robot.jpg',
                   'compact red box-shaped sidewalk delivery robot on four black wheels with no readable text'),
    'dog': (ASSETS/'dog.png', 'medium golden dog'),
    'horse': (ASSETS/'horse.png', 'horse walking at a steady pace'),
    'pig': (ASSETS/'pig.png', 'medium pig trotting near the edge of the road'),
    'car_1': (VEHICLES/'01_blue_beetle.jpg', 'small dark blue compact car'),
    'car_2': (VEHICLES/'02_orange_pickup.png', 'orange pickup truck'),
    'taxi': (VEHICLES/'03_pink_taxi.png', 'pink sedan'),
    'pedestrian': (ASSETS/'ordinary_person.png', 'adult pedestrian with natural anatomy'),
    'worker': (ASSETS/'road_worker.png', 'road worker wearing a high visibility vest'),
    'cone': (ASSETS/'cones_05.jpg', 'orange-and-white traffic cone'),
    'barrier': (ASSETS/'orange_barriers_03.jpg', 'short orange safety barrier'),
    'cargo': (ASSETS/'cargo_mattress.jpg', 'fallen mattress lying flat on the asphalt'),
    'bike': (TASK/'inputs/references/bike.png', 'one person riding a bicycle'),
    'no_u_turn': (TASK/'inputs/references/no_u_turn.png', 'white no U-turn sign with a red crossed-out U-turn arrow'),
    'no_left_turn': (TASK/'inputs/references/no_left_turn.png', 'white no left turn sign with a red crossed-out left arrow'),
    'no_right_turn': (TASK/'inputs/references/no_right_turn.png', 'white no right turn sign with a red crossed-out right arrow'),
}


def reference(spec):
    if spec['ref'] in REFERENCE_FILES:
        path, subject = REFERENCE_FILES[spec['ref']]
    else:
        from extension_events import PROPS
        path=TASK/'inputs/extension-assets/renders'/(spec['ref']+'.png')
        subject=PROPS[spec['ref']][1]
    detail = spec.get('appearance_action', 'stationary in the scene' if spec['motion']=='static'
                      else 'moving along the indicated road trajectory')
    return path, f'One {subject}, {detail}. Preserve the identity, size and placement in every frame.'


def visible_exposures(projections, *, max_overlap=.60):
    qualified=[]
    for camera_boxes in projections.values():
        boxes=np.asarray(camera_boxes)[:,list(camera.HISTORY_INDICES),:]
        extent=np.maximum(boxes[:,:,2:]-boxes[:,:,:2],0)
        area=np.prod(extent,axis=-1)
        qualified_view=area>=160
        for i,box in enumerate(boxes):
            for j,other in enumerate(boxes):
                if i==j:
                    continue
                lower=np.maximum(box[:,:2],other[:,:2])
                upper=np.minimum(box[:,2:],other[:,2:])
                covered=np.prod(np.maximum(upper-lower,0),axis=-1)
                qualified_view[i] &= covered<=max_overlap*area[i]
        qualified.append(qualified_view)
    return np.any(np.stack(qualified),axis=0).sum(axis=1)


def render_identity(case):
    fields=('sample_id','token','log','index','t0_us','actors')
    return {field:case[field] for field in fields}


def recorded_projections(scene,views,actors):
    original=[dict(actor,waypoints=actor['recorded_waypoints']) for actor in actors
              if 'recorded_waypoints' in actor]
    if not original:
        return {}
    boxes=camera.regions_for_case(scene,views,original)
    order={actor['id']:index for index,actor in enumerate(original)}
    empty=[[0,0,0,0] for _ in range(57)]
    return {cam:[boxes[cam][order[actor['id']]] if actor['id'] in order else empty for actor in actors]
            for cam in views}


def resolve_staged_id(case):
    key=case['sample_id']
    source=TASK/'data/staged'/key
    metadata=source/'case.json'
    if not metadata.is_file():
        return case
    if render_identity(json.loads(metadata.read_text()))==render_identity(case):
        return case
    digest=sha256(json.dumps(render_identity(case),sort_keys=True).encode()).hexdigest()[:12]
    return dict(case,sample_id=f'{key}e{digest}',native_scored_sample_id=case.get('native_scored_sample_id',key))


def prepare_case(case, sources, direct_frames=False):
    dest = TASK/'data/staged'/case['sample_id']
    dest.mkdir(parents=True, exist_ok=True)
    identity=render_identity(case)
    signature=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    complete=dest/('render-inputs-direct.json' if direct_frames else 'render-inputs.json')
    if (dest/'case.json').is_file():
        previous=json.loads((dest/'case.json').read_text())
        if render_identity(previous)!=identity:
            raise ValueError(f'Existing render inputs use different scene content: {case["sample_id"]}')
    if complete.is_file():
        prior=json.loads(complete.read_text())
        if prior.get('case_sha256')==signature and all(
            Path(row.get('source_frames',row.get('video'))).is_file() and
            all(Path(obj['mask']['path']).is_file() for obj in row['objects']) for row in prior['rows']
        ):
            return prior['rows']
    camera.actor_pose = actor_pose
    scene = Scene(case['log'], case['index'])
    if scene.origin['token'] != case['token'] or scene.time_us != case['t0_us']:
        raise ValueError(f'Unknown source episode {case["sample_id"]}')
    views = camera.camera_windows(scene, sources)
    projections = camera.regions_for_case(scene, views, case['actors'])
    original = recorded_projections(scene,views,case['actors'])
    if np.any(visible_exposures(projections)<2):
        raise ValueError(f'Inadequate separately visible training frames for {case["sample_id"]}')
    rows, visible_at_history = [], set()
    for name in VIEWS:
        view = views[name]
        metadata = {k:np.asarray(v).tolist() for k,v in view.items() if k!='files'}
        metadata['files'] = [str(p) for p in view['files']]
        metadata['projection_xyxy'] = projections[name]
        if original:
            metadata['recorded_projection_xyxy'] = original[name]
        objects=[]
        for j,(spec, boxes) in enumerate(zip(case['actors'],projections[name],strict=True)):
            bb = np.asarray(boxes)
            area = (bb[:,2]-bb[:,0])*(bb[:,3]-bb[:,1])
            if np.any(area[list(camera.HISTORY_INDICES)]>=160):
                visible_at_history.add(spec['id'])
            box_sets=[bb]
            if name in original:
                box_sets.append(np.asarray(original[name][j]))
            valid=np.logical_or.reduce([regions[:,2]>regions[:,0] for regions in box_sets])
            if not valid.any():
                continue
            mask = np.zeros((57, camera.HEIGHT, camera.WIDTH), dtype=bool)
            for regions in box_sets:
                for i,(x0,y0,x1,y1) in enumerate(regions):
                    if x1>x0:
                        mask[i,y0:y1,x0:x1]=True
            track = spec['id']
            npz = dest/f'{name}-{track}.npz'
            np.savez_compressed(npz, track_id=track, valid=valid, shape=mask.shape,
                                packed=np.packbits(mask,axis=-1))
            photo, caption = reference(spec)
            objects.append(dict(track_id=track, category=spec['category'], mask={'path':str(npz)},
                                reference_path=str(photo), reference_sha256=camera.sha(photo), caption=caption))
        metadata['objects'] = objects
        metadata_path=dest/f'{name}.json'
        save_json(metadata_path, metadata)
        if objects:
            key = f'{case["sample_id"]}--{name}'
            row=dict(sample_id=key, clip_id=case['token'], width=832, height=480, num_frames=57,
                     fps=8, objects=objects, global_caption='Realistic driving-camera footage. Preserve the '
                     'road, markings, lighting and recorded traffic. Place each new object in its region.')
            if original:
                row['global_caption']+=' Render one replacement vehicle along the indicated position. Keep the vacated road clear.'
            if direct_frames:
                row.update(source_frames=str(metadata_path),source_frames_sha256=camera.sha(metadata_path))
            else:
                origin=dest/f'{name}.mkv'
                camera.save_video([camera.input_rgb(p) for p in view['files']], origin)
                row['video']=str(origin)
            rows.append(row)
    if visible_at_history != {spec['id'] for spec in case['actors']} or not rows:
        raise ValueError(f'Actors not visible to Edge in {case["sample_id"]}: {sorted(visible_at_history)}')
    save_json(dest/'case.json', case)
    save_json(complete,dict(case_sha256=signature,rows=rows))
    return rows


@lru_cache(maxsize=1)
def paths():
    return source_paths()


def prepare_job(job):
    case,direct_frames=job
    try:
        dest=TASK/'data/staged'/case['sample_id']
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/'.prepare.lock').open('a') as lock:
            flock(lock,LOCK_EX)
            return prepare_case(case,paths(),direct_frames),None
    except (OSError,ValueError,LookupError) as error:
        return [],dict(sample_id=case['sample_id'],error=type(error).__name__,details=str(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--direct-frames',action='store_true',help='reference the immutable calibrated source frames')
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(prepare_job,((case,args.direct_frames) for case in cases)))
    output=[row for rows,_ in results for row in rows]
    rejects=[reason for _,reason in results if reason]
    if not output:
        raise ValueError(f'No usable conditions prepared: {rejects[:8]}')
    temporary = args.manifest.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row)+'\n' for row in output))
    temporary.replace(args.manifest)
    save_json(args.manifest.with_suffix('.summary.json'),dict(status='READY',
              scenes=len(cases)-len(rejects),cameras=len(output),rejected=rejects))
    print(f'STAGED {len(cases)-len(rejects)}/{len(cases)} episodes, {len(output)} edited cameras', flush=True)


if __name__ == '__main__':
    main()
