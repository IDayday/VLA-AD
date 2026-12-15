"""Index only original TRAIN-backed synthetic clips and check whether the two published teachers share the observed prefix."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import numpy as np
from PIL import Image

from pack_labels import atomic_json
from vlm_prefix import relative_poses,observations

ROOT=Path(__file__).resolve().parents[1]
DATA=Path('/mnt/data/simscale/dataset')
ORIGINAL=Path('/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/DATA.json')
TEACHERS=('pdm','recovery')


def ident(s):
    return hashlib.sha256(('simscale-train-only/'+s).encode()).digest()


def scan(folder,known,train):
    roster={}
    counts=Counter()
    for e in os.scandir(folder):
        if not e.name.endswith('.pkl'):continue
        log,token,wave=e.name[:-4].rsplit('-',2)
        raw=known.get(token)
        if raw is None or raw['log_name']!=log:
            counts['unknown_original_token_or_log']+=1
        elif token not in train:
            counts['not_in_original_TRAIN']+=1
        else:
            if e.name in roster:raise ValueError('Duplicate public synthetic clip')
            roster[e.name]=(log,token,raw['session'])
            counts['eligible']+=1
    return roster,dict(counts)


def current_aux(states):
    return observations(states[:4])[-1]


def load_pair(name,round_id):
    selected=[]
    for role in TEACHERS:
        group=f'synthetic_reaction_{role}_v1.0-{round_id}'
        f=DATA/'navsim_logs'/group/name
        frames=pickle.loads(f.read_bytes())
        if len(frames)!=12:raise ValueError('Expected 4 historical and 8 future frames')
        paths=[DATA/'sensor_blobs'/group/frame['cams']['CAM_F0']['data_path'] for frame in frames]
        selected.append((frames,paths))
    (a,ap),(b,bp)=selected
    history_pose=np.max(np.abs(np.asarray([f['ego2global_translation'] for f in a[:4]])-
                               np.asarray([f['ego2global_translation'] for f in b[:4]])))
    current_equal=bool(np.array_equal(current_aux(a),current_aux(b)))
    future=[relative_poses(fr,3)[4:] for fr in (a,b)]
    errors=np.linalg.norm(future[0][:,:2]-future[1][:,:2],axis=-1)
    images=[]
    for left,right in zip(ap[:4],bp[:4],strict=True):
        if left.exists() and right.exists():
            a_bytes,b_bytes=left.read_bytes(),right.read_bytes()
            first=hashlib.sha256(a_bytes).hexdigest()
            second=hashlib.sha256(b_bytes).hexdigest()
            px=0. if first==second else float(np.mean(np.abs(np.asarray(Image.open(left),dtype=np.int16)-
                                                                     np.asarray(Image.open(right),dtype=np.int16))))
            images.append({'left':first,'right':second,'identical_bytes':first==second,'mean_absolute_pixel':px})
        else:images.append({'missing':True})
    return {'file':name,'round':round_id,'timestamps_equal':all(f['timestamp']==h['timestamp'] for f,h in zip(a,b)),
            'observed_aux_equal':current_equal,'history_position_abs_max_m':float(history_pose),
            'history_front':images,'pseudo_expert_ADE_m':float(errors.mean()),'pseudo_expert_FDE_m':float(errors[-1]),
            'future_front_files_per_teacher':[sum(p.is_file() for p in paths[4:]) for paths in (ap,bp)]}


def main():
    ref=json.loads(ORIGINAL.read_bytes())
    train={ref['rows'][i]['token'] for i in ref['indices']['TRAIN']}
    known={x['token']:x for x in ref['rows']}
    output=ROOT/'cache/simscale-inventory'
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    fixtures=[]
    for r in range(5):
        lists={}
        counts={}
        for role in TEACHERS:
            lists[role],counts[role]=scan(DATA/'navsim_logs'/f'synthetic_reaction_{role}_v1.0-{r}',known,train)
        common=sorted(set(lists['pdm'])&set(lists['recovery']),key=ident)
        if not common:raise ValueError('No TRAIN-backed teacher pair')
        path=output/f'common-round-{r}.json'
        atomic_json(path,{'origin_split':'TRAIN','round':r,'files':[dict(name=n,log=lists['pdm'][n][0],
            origin=lists['pdm'][n][1],session=lists['pdm'][n][2]) for n in common]})
        distinct={}
        for name in common:
            distinct.setdefault(lists['pdm'][name][2],name)
            if len(distinct)==6:break
        fixtures.extend(load_pair(n,r) for n in distinct.values())
        results.append({'round':r,'counts':counts,'paired':len(common),'recordings':len({v[2] for v in lists['pdm'].values()}),
                        'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        print(r,counts,len(common),flush=True)
    dst=ROOT/'evidence/simscale-inventory.json'
    atomic_json(dst,{'scope':'filename and original-parent membership on ten packages; 30 original TRAIN-backed log pairs inspected',
            'original_manifest_sha256':hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
            'rounds':results,'fixtures':fixtures,'remote_download_bytes':0})


if __name__=='__main__':main()
