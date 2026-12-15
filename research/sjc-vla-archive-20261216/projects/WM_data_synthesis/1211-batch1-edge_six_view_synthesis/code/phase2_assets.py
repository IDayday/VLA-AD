"""Stage metric splat assets and per-scene manifests for the native NuRec edit RPC."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phase2_candidates import CLASSES, TASK, save_json


BANK=Path('/mnt/data/NavSafe/asset')
GAITS=Path('/mnt/data/NavSafe/gait_bank')
OUT=TASK/'data/phase2-nurec'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_ply(path):
    with path.open('rb') as stream:
        header=[]
        names=[]
        while line:=stream.readline():
            header.append(line)
            if line.startswith(b'property '):
                dtype,name=line.split()[1:]
                if dtype!=b'float':
                    raise ValueError(f'Expected a float Gaussian vertex property in {path}')
                names.append(name.decode())
            if line == b'end_header\n':
                break
        if b'format binary_little_endian 1.0\n' not in header:
            raise ValueError(f'Expected a little-endian Gaussian PLY: {path}')
        return b''.join(header),names,np.frombuffer(stream.read(),dtype='<f4').reshape(-1,len(names)).copy()


def pack_actor(actor, dest):
    bank=None
    if actor.get('gait'):
        gait=GAITS/actor['gait']
        bank=json.loads((gait/'bank.json').read_text())
        files=[gait/path for path in bank['phases']]
        if [sha(p) for p in files]!=bank['phases_sha256']:
            raise ValueError('The dog pose bank differs from its manifest')
        if actor['speed_mps']>.5*bank['stride_m']*10:
            raise ValueError('Dog gait exceeds the 10 Hz sampling limit')
        actor['stride_m']=bank['stride_m']
    else:
        files=[BANK/actor['asset']]
    data=[read_ply(p) for p in files]
    points=np.concatenate([a[:,:3] for _,_,a in data])
    lo,hi=np.quantile(points,[.005,.995],axis=0)
    target=np.asarray(actor['size'])[[0,2,1]]  # Asset files are Y-up, cuboids are Z-up.
    fit=min(1.0,float(np.min(target/(hi-lo))))
    origin=(lo+hi)/2
    offset=-(origin*fit)
    offset[1]=-target[1]/2-lo[1]*fit
    after={}; receipts=[]
    for i,(src,(header,names,values)) in enumerate(zip(files,data,strict=True)):
        key=actor['id'] if bank is None else f"{actor['id']}__p{i}"
        path=dest/f'{key}.ply'
        rpc_scale=float(max(actor['size']))
        # Native NuRec applies max(L,W,H) on insertion. Preserve metric coordinates here.
        values[:,:3]=(values[:,:3]*fit+offset)/rpc_scale
        for field in ('scale_0','scale_1','scale_2'):
            values[:,names.index(field)]+=np.log(fit/rpc_scale)
        with path.open('wb') as stream:
            stream.write(header); stream.write(values.tobytes())
        after[key]=str(path)
        receipts.append(dict(source=str(src),sha256=sha(src),output=str(path),output_sha256=sha(path),
                             input_axes='X forward, Y up',metric_scale=fit,rpc_scale=rpc_scale,
                             translate_y_up_m=offset.tolist(),input_quantiles_m=[lo.tolist(),hi.tolist()]))
    actor.update(visual_assets=after,asset_provenance=receipts)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--choose',nargs=3,required=True,metavar='CLIP_ID')
    args=parser.parse_args()
    if len(set(args.choose))!=3:
        raise ValueError('Use a distinct base recording per category')
    shortlist=json.loads((TASK/'work/phase2-nurec/candidates.json').read_text())
    result=[]
    for kind,clip in zip(CLASSES,args.choose,strict=True):
        case=next(c for c in shortlist[kind] if c['clip_id']==clip)
        root=OUT/kind
        assets=root/'assets'
        assets.mkdir(parents=True,exist_ok=True)
        for actor in case['actors']:
            pack_actor(actor,assets)
        save_json(root/'scene.json',case)
        result.append(dict(category=kind,manifest=str(root/'scene.json'),clip_id=clip,uuid=case['uuid']))
    save_json(OUT/'scenes.json',result)


if __name__=='__main__':
    main()
