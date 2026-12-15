"""Diversify VACE references only; preserve every accepted geometry and expert label."""
import argparse,json
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from camera import sha
from event_motion import actor_pose
from extension_events import PROPS
from geometry import save_json
from prepare_inputs import TASK,REFERENCE_FILES,reference

BANK=TASK/'inputs/extension-assets'
CAPTIONS={
'commons_0':'silver compact four-door sedan',
'commons_6':'light silver compact three-door hatchback',
'commons_10':'grey five-door hatchback with dark rear glass',
'commons_19':'red compact crossover SUV with a closed rear hatch',
'commons_28':'deep blue family sedan',
'commons_30':'white pickup truck with an open cargo bed',
'commons_43':'red compact hatchback',
'commons_52':'white crossover SUV with roof rails',
'commons_59':'silver compact sedan with rectangular tail lights',
'front_0':'silver sedan with a horizontal grille',
'front_1':'dark grey minivan with a high roof',
'front_2':'white compact hatchback',
'front_3':'white crossover SUV',
'side_0':'dark grey sedan',
'side_1':'silver crossover with dark wheels',
'side_2':'charcoal compact crossover SUV',
'rider_0':'cyclist in dark clothing riding an upright bicycle',
'walker_0':'adult pedestrian in a grey top and dark trousers',
'walker_1':'adult pedestrian wearing a dark blue T-shirt and long trousers',
'cc_extra_0':'cyclist wearing a helmet and a yellow jersey on a road bicycle',
'cc_extra_3':'medium short haired brown dog',
'cc_extra_8':'black and tan German shepherd dog'}
CROPS={'cc_extra_0':[345,12,837,545],'cc_extra_3':[180,265,575,495]}
POOLS={
'car_1':dict(front=['front_2','commons_43'],side=['side_0','commons_10','commons_6'],rear=['commons_6','commons_10','commons_0']),
'car_2':dict(front=['front_1','front_3'],side=['side_1','side_2','commons_19'],rear=['commons_30','commons_19','commons_52']),
'taxi':dict(front=['front_0'],side=['side_0','commons_28'],rear=['commons_0','commons_28','commons_59'])}


def read(path):
    return json.loads(path.read_text())


def assets():
    bank={}
    for name,(path,caption) in REFERENCE_FILES.items():
        if path.exists():bank[name]=dict(id=name,path=str(path),sha256=sha(path),caption=caption,origin='baseline')
    for item in read(BANK/'renders.json'):
        bank[item['id']]=dict(item,origin='polyhaven_3d')
    for filename,origin in [('commons.json','commons_cc0'),('previews.json','commons_cc0'),('train/crops.json','nuplan_train_crop')]:
        for item in read(BANK/filename):
            key=item['id']
            if key not in CAPTIONS:continue
            bank[key]=dict(item,caption=CAPTIONS[key],origin=origin)
            if sha(Path(item['path']))!=item['sha256']:raise ValueError(key)
    if not CAPTIONS.keys()<=bank.keys():raise ValueError('Incomplete reference bank')
    return bank


def choose(case,actor,bank,pinned,used):
    key=case['sample_id']
    original=actor['ref']
    if key in pinned or original in PROPS:return original
    if original in POOLS:
        if {'car_1','car_2'}<={a['ref'] for a in case['actors']}:return original
        # Distinguish the original asset family from the actual reference.
        x,y,yaw=actor_pose(actor,np.array([-.5]))[0]
        relative=np.cos(yaw-np.arctan2(y,x))
        direction='front' if relative<-.5 else 'rear' if relative>.52 else 'side'
        choices=POOLS[original][direction]
    elif original=='bike':
        choices=['rider_0','cc_extra_0']
    elif original=='dog':
        choices=['cc_extra_3','cc_extra_8']
    elif original=='pedestrian':
        choices=['walker_0','walker_1']
    else:
        return original
    options=[photo for photo in [original,*choices] if bank[photo].get('session')!=case['session']
             and photo not in used]
    if not options:return original
    marker=sha256((key+'--'+actor['id']).encode()).digest()
    return options[int.from_bytes(marker[:4],'big')%len(options)]


def apply(root):
    bank=assets()
    source=root/'camera-edits.jsonl'
    raw=root/'camera-edits.original.jsonl'
    if not raw.exists():raw.write_bytes(source.read_bytes())
    pinned={r[1] for r in read(TASK/'data/dsw-reviewed-samples/index/TRAIN.json')}
    pilot=read(TASK/'work/extension/pilot/selection.json')[0]['sample_id']
    scenes=read(root/'scenes-for-training.json')
    assigned={};by_code=defaultdict(Counter);before=Counter();counts=Counter()
    changed=Counter(); changed_cases=set()
    for i,case in enumerate(scenes):
        key=case['sample_id'];used=set()
        for actor in case['actors']:
            original=actor['ref']
            picked=choose(case,actor,bank,pinned,used)
            if key==pilot:picked='commons_19'
            if original!=picked:
                changed_cases.add(key)
                changed['base' if i<6000 else 'extension']+=1
            used.add(picked)
            record=bank[picked]
            category=case['event']['kind']
            if i<6000:before[original]+=1
            by_code[category][picked]+=1
            counts[picked]+=1
            assigned[key,actor['id']]=(actor,picked,record)
    seen=set()
    pending=source.with_suffix('.tmp')
    with pending.open('w') as fp:
        for line in raw.open():
            row=json.loads(line)
            key=row['sample_id'].split('--')[0]
            for obj in row['objects']:
                actor,picked,record=assigned[key,obj['track_id']]
                seen.add((key,obj['track_id']))
                original=actor['ref']
                if original!=picked:
                    if 'source_frames' not in row:raise ValueError('Expected direct exposure inputs')
                    _,caption=reference(actor)
                    if caption!=obj['caption']:raise ValueError('Reference caption mismatch')
                    updated=caption.replace(bank[original]['caption'],record['caption'],1)
                    if updated==caption:raise ValueError('Subject not identified')
                    obj.update(reference_path=record['path'],reference_sha256=record['sha256'],
                               variant=picked,caption=updated)
                    if picked in CROPS:obj['reference_crop_xyxy']=CROPS[picked]
                elif original in PROPS:
                    obj['variant']=original
                if record['sha256']!=obj['reference_sha256']:raise ValueError(f'Appearance changed {key}')
            fp.write(json.dumps(row)+'\n')
    if set(assigned)!=seen:raise ValueError('Actor has no reference in any camera')
    pending.replace(source)
    origins=Counter()
    for key,n in counts.items():origins[bank[key]['origin']]+=n
    save_json(root/'appearance-assignments.json',{case['sample_id']:{a['id']:assigned[case['sample_id'],a['id']][1]
              for a in case['actors']} for case in scenes})
    save_json(root/'asset-inventory.json',{k:bank[k] for k in counts})
    receipt=dict(status='PASS',episodes=len(scenes),actors=sum(counts.values()),
        before=before,after=counts,by_category=by_code,by_origin=origins,distinct_before=len(before),
        distinct_after=len(counts),changed_episodes=len(changed_cases),changed_actors=changed,
        distinct_vehicles=len([k for k in counts if k in POOLS or k.startswith(('commons_','front_','side_'))]),
        input_sha256=sha(source),source_sha256=sha(raw),training_label_sha256=sha(root/'scenes-for-training.json'))
    save_json(root/'appearance.json',receipt)
    print('APPEARANCE',len(scenes),len(counts),dict(origins),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('preflight',type=Path)
    apply(p.parse_args().preflight)
