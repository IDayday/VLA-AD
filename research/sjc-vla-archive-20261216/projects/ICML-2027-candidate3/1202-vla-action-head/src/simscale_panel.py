"""Freeze physically related synthetic histories with auditable, original-TRAIN parentage."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

from pack_labels import atomic_json
from simscale_inventory import DATA,ORIGINAL,ROOT
from vlm_prefix import observations,relative_poses

DEST=ROOT/'cache/simscale-panel'
PANEL=DEST/'train-16384.json'


def key(text):
    return hashlib.sha256(('simscale-branch-panel/'+text).encode()).digest()


def read_case(row):
    group=f'synthetic_reaction_{row["teacher"]}_v1.0-{row["round"]}'
    source=DATA/'navsim_logs'/group/row['file']
    with source.open('rb') as stream:frames=pickle.load(stream)
    if len(frames)!=12 or frames[3]['scene_token'].split('-')[0]!=row['origin']:
        raise ValueError(f'Unexpected release schema or parent {source}')
    times=np.asarray([f['timestamp'] for f in frames],dtype=np.int64)
    if np.any(np.abs(np.diff(times)-500000)>60000):
        raise ValueError(f'Unexpected recorded time grid {source}')
    return frames,DATA/'sensor_blobs'/group


def observed_and_label(row):
    frames,sensor=read_case(row)
    states=frames[:4]
    image=sensor/frames[3]['cams']['CAM_F0']['data_path']
    if not image.is_file():raise FileNotFoundError(image)
    aux=observations(states)[-1]
    target=relative_poses(frames,3)[4:]
    if not np.isfinite(target).all() or target.shape!=(8,3):
        raise ValueError('Invalid four-second pseudo-expert output')
    return image,states,aux,target


def prepare():
    by_origin=defaultdict(list)
    for r in range(5):
        path=ROOT/'cache/simscale-inventory'/f'common-round-{r}.json'
        for entry in json.loads(path.read_bytes())['files']:
            by_origin[entry['origin']].append((r,entry))
    previous=json.loads((ROOT/'cache/opportunity/pilot-panel.json').read_bytes())['rows']
    groups={j['source']:j['part'] for j in previous}
    grouped=defaultdict(list)
    for token,entries in by_origin.items():
        if len(entries)>=3:
            grouped[groups[entries[0][1]['session']]].append(token)
    rows=[]
    for part,n in [('fit',3072),('val',512),('hold',512)]:
        ordered=sorted(grouped[part],key=key)
        first={}
        for t in ordered:
            session=by_origin[t][0][1]['session']
            first.setdefault(session,t)
        required=set(first.values())
        origins=[*first.values(),*[t for t in ordered if t not in required][:n-len(required)]]
        if len(origins)!=n:raise ValueError('Too few independent parent clips')
        for origin in origins:
            variants=sorted(by_origin[origin],key=lambda e:key(origin+'/'+str(e[0])))
            chosen=[('pdm',*e) for e in variants[:3]]+[('recovery',*variants[0])]
            for label,round_no,entry in chosen:
                uid=hashlib.sha256(f'{label}/{round_no}/{entry["name"]}'.encode()).hexdigest()[:24]
                rows.append({'uid':uid,'origin':origin,'session':entry['session'],'log':entry['log'],
                             'teacher':label,'round':round_no,'file':entry['name'],'part':part})
    if len({r['uid'] for r in rows})!=16384:raise ValueError('Duplicate synthetic training observation')
    represented={r['session'] for r in rows}
    eligible={members[0][1]['session'] for members in by_origin.values() if len(members)>=3}
    if represented!=eligible:raise ValueError('Lost a source recording with enough observed simulation branches')
    DEST.mkdir(parents=True,exist_ok=True)
    data={'scope':'synthetic histories whose original parent belongs only to TRAIN',
          'original_train_recordings':len(groups),'represented_recordings':len(represented),
          'without_three_common_rounds':sorted(set(groups)-represented),
          'membership_sha256':hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),'rows':rows,
          'note':'PDM pseudo-expert is primary; recovery imitation provenance spans the public NAVTRAIN dictionary and is reserved for sensitivity'}
    if PANEL.exists():
        if json.loads(PANEL.read_bytes())!=data:raise ValueError('Frozen synthetic panel changed')
    else:atomic_json(PANEL,data)
    print(len(rows),len({r['origin'] for r in rows}),hashlib.sha256(PANEL.read_bytes()).hexdigest())


if __name__=='__main__':prepare()
