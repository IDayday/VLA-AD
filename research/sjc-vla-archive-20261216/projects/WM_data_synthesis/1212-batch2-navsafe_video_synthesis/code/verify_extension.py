"""Validate appearance-only changes, mapping provenance, ranking, and expert labels."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path
import json
import numpy as np
from camera import sha
from extension_allocate import check_semantics
from extension_windows import BASE,CODES
from geometry import LABEL_TIME,save_json
from prepare_inputs import TASK


def read(path):return json.loads(path.read_text())


def require(condition,message):
    if not condition:raise ValueError(message)


def verify(prepared,rows):
    prior=read(BASE/'scenes-for-training.json')
    require(len(prior)==6000 and prior==rows[:6000],'Previously verified training geometry changed')
    ranking=read(TASK/'inputs/navsafe-ranking-7000.json')
    require([r['event']['kind'] for r in rows]==[item['category'] for item in ranking['ranking']
            for _ in range(item['planned_samples'])],'Priority or quotas changed')
    bank=read(prepared/'asset-inventory.json')
    allocation=read(prepared/'appearance-assignments.json')
    appearance=read(prepared/'appearance.json')
    assigned={(key,track):ref for key,tracks in allocation.items() for track,ref in tracks.items()}
    require(len({v['sha256'] for v in bank.values()})==len(bank),'Duplicated reference file content')
    require(appearance['after']==Counter(assigned.values()),'Incorrect reference histogram')
    seen=set()
    with (prepared/'camera-edits.original.jsonl').open() as before, (prepared/'camera-edits.jsonl').open() as after:
        for source,updated in zip(before,after,strict=True):
            original,row=json.loads(source),json.loads(updated)
            key=row['sample_id'].split('--')[0]
            for old,new in zip(original['objects'],row['objects'],strict=True):
                pair=key,new['track_id']
                identity=assigned[pair]
                seen.add(pair)
                require(new['reference_sha256']==bank[identity]['sha256'] and new['reference_path']==bank[identity]['path'],
                        f'Unbound appearance {pair}')
                for field in ['reference_sha256','reference_path','variant','caption','reference_crop_xyxy']:
                    old.pop(field,None);new.pop(field,None)
            require(original==row,f'Non-appearance camera content changed for {key}')
    require(seen==set(assigned),'Missing object reference')
    metrics=('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
             'traffic_light_compliance','time_to_collision_within_bound')
    for row in rows:
        poses=np.asarray(row['poses_local'])
        require(poses.shape==(65,3) and np.isfinite(poses).all() and np.allclose(row['pose_time_s'],LABEL_TIME)
                and all(row['selected']['native_metrics'][k]==1 for k in metrics),'Invalid trajectory')
        for ref in allocation[row['sample_id']].values():
            require(bank[ref].get('session')!=row['session'],'Reference comes from the same training session')
    delta=rows[len(prior):]
    group=defaultdict(list)
    for r in delta:
        require(check_semantics(r),'Missing event semantics for '+r['sample_id'])
        group[r['event']['kind']].append(r)
    require(set(group)==set(CODES),'Expected all eight added categories')
    details={}
    for code,items in group.items():
        refs=Counter(photo for row in items for photo in allocation[row['sample_id']].values())
        details[code]=dict(count=len(items),cities=Counter(r['map'] for r in items),
                   sessions=len({r['session'] for r in items}),sources=Counter(r['origin'] for r in items),
                   layouts=Counter(r['event']['road_feature'] for r in items),
                   edited_cameras=sum(len(r['proposed_render_views']) for r in items),unique_assets=len(refs),assets=refs)
    via_3d=sum(1 for r in delta if any(bank[k]['origin']=='polyhaven_3d' for k in allocation[r['sample_id']].values()))
    sources={name:Counter() for name in ['base','extension']}
    for i,row in enumerate(rows):
        for k in allocation[row['sample_id']].values():
            sources['base' if i<6000 else 'extension'][bank[k]['origin']]+=1
    ref_meta=[scene for r in ranking['ranking'][20:] for scene in r['reference_scenes']]
    report=dict(status='INPUT_AUDIT_PASS',base_preserved=6000,added=len(delta),samples=len(rows),
                ranking_reference_count=len(ref_meta),ranking_reference_insertion_flags=sum(bool(s['inserted_actors']) for s in ref_meta),
                unique_original_decisions=len({r['token'] for r in rows}),extension_categories=details,
                extension_sources=Counter(r['origin'] for r in delta),extension_cities=Counter(r['map'] for r in delta),
                extension_primary=sum(r['allocation_spacing_us']>=4000000 for r in delta),
                extension_fill=sum(r['allocation_spacing_us']==2000000 for r in delta),
                extension_sessions=len({r['session'] for r in delta}),total_references=len(bank),
                vehicle_references=appearance['distinct_vehicles'],references_by_source=sources,
                mesh_derived_hazard_episodes=via_3d,appearance_manifest=str(prepared/'appearance.json'),
                verified_training_sha256=sha(prepared/'scenes-for-training.json'),submitted=False)
    save_json(prepared/'extension-audit.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('prepared',type=Path)
    folder=p.parse_args().prepared.resolve()
    print(verify(folder,read(folder/'scenes-for-training.json'))['status'])
