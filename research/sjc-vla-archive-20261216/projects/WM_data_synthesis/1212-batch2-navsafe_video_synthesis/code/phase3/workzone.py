"""Isolated paired trial. The same source, footprints, trajectories, seed and number of denoising steps."""
from common import *
from batch_edits import freeze
from budget import register

def recondition(row):
    objects=row['objects']
    if {obj['category'] for obj in objects}!={'barrier','traffic_cone'} or len(objects)!=2:
        raise ValueError('Expected one barrier and one cone')
    row['global_caption']=('A forward facing dashcam slowly approaches temporary street maintenance equipment on the asphalt. '
        'A bright orange plastic roadworks barricade with white reflective rectangles and open vertical slats faces the dashcam. '
        'A separate orange traffic cone with white bands stands beside the barricade. Both are stationary on the pavement. '
        'The open roadway, pavement markings and the surrounding street stay unchanged.')
    for obj in objects:
        if obj['category']=='barrier':
            if Path(obj['reference_path']).name!='orange_barriers_03.jpg':raise ValueError('Wrong barricade')
            obj['reference_crop_xyxy']=[96,257,385,498]
            obj['caption']=('One fixed orange plastic construction barricade, broad rectangular open frame with vertical slots, '
              'white reflective patches along its top rail and two dark flat feet on the pavement. '
              'The front face is broadside to the approaching camera. It stays planted in exactly the same place.')
        else:
            if Path(obj['reference_path']).name!='cones_05.jpg':raise ValueError('Wrong cone')
            obj['reference_crop_xyxy']=[210,91,971,1439]
            obj['caption']=('A single upright orange traffic cone with three white reflective stripes, a tapered tip and a flat square base. '
              'Fixed on the asphalt beside the roadworks barrier. The base stays in one place.')
    return row

def main():
    p=ROOT/'workzone';p.mkdir(exist_ok=True)
    original=ROOT/'demo'
    plan=read(original/'plan.json')
    labels=read(original/'selected.json')
    episode,=lines(original/'episodes.jsonl')
    c,=episode['cameras']
    recondition(c)
    save_json(p/'selected.json',labels)
    save_json(p/'scenes-for-training.json',labels)
    manifest=p/'episodes.jsonl'
    freeze(manifest,[episode])
    save_json(p/'plan.json',dict(plan,preflight=str(p),source_sha256=digest(p/'scenes-for-training.json'),
        nodes=[dict(manifest=str(manifest),run=str(p/'run'),sha256=digest(manifest))]))
    register('phase3-i2-02','reserve',[episode],'首轮生成目标类别错误，用同底片同参数核验具体场景描述和参考裁切')
if __name__=='__main__':main()
