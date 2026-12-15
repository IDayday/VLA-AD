"""One-camera diagnostic only. Reuse the exact source and mask of the original first view."""
from copy import deepcopy
from pathlib import Path
from PIL import Image
from cohort import WORK, REC, TASK, AUDIT, lines, read, digest, save

ROOT = TASK/read(REC/'freeze.json')['source']/'quality'
TRIAL = WORK/'condition-test'
PREFIX = 'Real footage from a moving car. Preserve the original road, lighting, background and all recorded traffic. '


def reference(source):
    sid=source['sample_id']
    view=read(TASK/'data/staged'/sid/'CAM_F0.json')
    x,y,u,v=view['projection_xyxy'][0][56]
    file=ROOT/source['shard']/'train/index/pixels'/sid/'CAM_F0-3.png'
    path=TRIAL/(sid+'.png')
    with Image.open(file) as im:
        im.crop((x-4,y-4,u+4,v+4)).save(path)
    return path


def original(r):
    sid=r['sample_id']
    root=(ROOT/r['shard']/'collected'/(sid+'--CAM_F0.json')).resolve(strict=True).parent
    manifest=root.parent/'episodes'/sid/'anchors.jsonl'
    camera,=lines(manifest)
    proof=read(root/(camera['sample_id']+'.json'))
    assert proof['manifest_sha256']==digest(manifest) and proof['steps']==30 and proof['seed']==1212
    assert len(camera['objects'])==1
    return camera,manifest


def condition(row,number,refs):
    cam,manifest=original(row)
    obj,=cam['objects']
    old=deepcopy(obj)
    category=row['category']
    target='front'
    if category=='R-2':
        color='dark' if obj.get('variant')=='rider_0' else 'yellow'
        donor=refs[46 if color=='dark' else 'D08']
        assert donor['session']!=row['session']
        source=reference(donor)
        obj.pop('reference_crop_xyxy',None)
        obj['reference_path']=str(source)
        obj['reference_sha256']=digest(source)
        target='rear'
        text=(f'The camera follows one cyclist in a {color} top riding away from the camera in the same direction. '
              'Rear view throughout: show the back of the rider, the back of the head, the seat and the rear wheel. '
              'The rider faces down the street and pedals forward on two wheels on the asphalt.')
    elif category=='R-3':
        color='red' if row['actors'][0]['ref']=='coco_robot' else 'white'
        target='robot'
        text=(f'One small {color} sidewalk delivery robot, a rigid parcel compartment with a black base and visible '
              'black wheels on pavement at the road edge. The wheels stay in contact with the ground and cast a '
              'small contact shadow throughout. Keep the whole robot visible as it approaches the crossing.')
    elif category=='C-7':
        text=('An oncoming silver sedan is approaching directly toward this camera in the opposite lane. '
              'Front view throughout. Its windshield, grille and both headlights face the camera.')
        source=TASK/'inputs/extension-assets/train/front_0.png'
        obj.pop('reference_crop_xyxy',None)
        obj['reference_path']=str(source)
        obj['reference_sha256']=digest(source)
    else:
        target='left'
        text=('One silver sedan entering the intersection from the right, travelling toward the left of the image. '
              'Its front grille and headlights are on the LEFT end, the trunk on the RIGHT end. '
              'All four tires stay on the road surface, passing clear of the pavement and bollards.')
    obj['caption']=text
    cam['global_caption']=PREFIX+text
    spec=dict(number=number,sample_id=row['sample_id'],category=category,first_camera=cam['sample_id'].split('--')[1],
              before=str(manifest),expected=target,prior_reference=old['reference_path'],reference=obj['reference_path'],
              reference_changed=old['reference_sha256']!=obj['reference_sha256'],mask_sha256=digest(Path(obj['mask']['path'])))
    assert digest(Path(obj['reference_path']))==obj['reference_sha256']
    return cam,spec


def main():
    TRIAL.mkdir(exist_ok=True,parents=True)
    rows=lines(WORK/'screen.jsonl')
    by_id={r['sample_id']:r for r in rows}
    refs={r['number']:by_id[r['sample_id']] for p in ('observations.json','rider-observations.json') for r in read(AUDIT/p)}
    answers={x['sample_id']:x['description'] for x in lines(WORK/'focus-out.jsonl')}
    reversed_cars=[r for r in rows if r['category']=='C-7' and r['split']=='main' and
                   r['cameras']==['CAM_F0'] and len(r['actors'])==1 and
                   (answers.get(r['sample_id']) or {}).get('view')=='rear' and r['signals'][0]['front']<-1.5]
    refs.update(dict(zip(('C7a','C7b'),reversed_cars[:2],strict=True)))
    numbers=[3,18,'D01','D03','D10','D12','D02','D05',29,32,37,40,33,53,'C7a','C7b']
    cameras,specs=zip(*(condition(refs[n],n,refs) for n in numbers))
    assert len(set(c['sample_id'] for c in cameras))==16
    ledger=read(AUDIT.parent/'video-budget.json')
    assert ledger['remaining']['reserve']>=16
    path=TRIAL/'inputs.jsonl'
    if path.exists() and lines(path)!=list(cameras):
        raise ValueError('Diagnostic already frozen with different inputs')
    save(path,cameras)
    save(REC/'condition-inputs.json',dict(samples=specs,sha256=digest(path),seed=1212,steps=30))


if __name__=='__main__':
    main()
