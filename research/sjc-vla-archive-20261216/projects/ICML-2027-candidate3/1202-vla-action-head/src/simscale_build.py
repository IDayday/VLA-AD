"""Persist synthetic TRAIN metric caches, geometry, and independent single-action labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import errno
import hashlib
import json
import lzma
import multiprocessing as mp
from pathlib import Path
import pickle
import time
import numpy as np

from simscale_panel import PANEL,ROOT
import simscale_metrics as sim
from clean_bank import score
from clean_bank_score import V2_FIELDS
from pack_labels import atomic_json
from vlm_prefix import observations

OUT=ROOT/'cache/simscale-native-v1'


def target_path(uid):
    return OUT/'metric_caches'/uid[:2]/(uid+'.pkl.xz')


def get_cache(row):
    uid=row['uid']
    path=target_path(uid)
    if path.exists():
        return score.load_cache(path)
    _,cache=sim.scene_for(row)
    cache=replace(cache,file_path=path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data=lzma.compress(pickle.dumps(cache,pickle.HIGHEST_PROTOCOL),preset=1)
    score.atomic(path,data)
    return cache


def describe(cache):
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as S
    ego=cache.ego_state.rear_axle
    xy=np.array([ego.x,ego.y])
    layers=cache.drivable_area_map.get_indices_of_map_type([S.ROADBLOCK,S.INTERSECTION,S.DRIVABLE_AREA,S.CARPARK_AREA])
    polygons=cache.drivable_area_map._geometries
    area=unary_union([polygons[i] for i in layers])
    if area.is_empty:raise ValueError('No visible local drivable area')
    boundary=area.boundary
    lines=boundary.geoms if hasattr(boundary,'geoms') else (boundary,)
    seg_a=np.concatenate([np.array(line.coords)[:-1,:2] for line in lines])
    seg_b=np.concatenate([np.array(line.coords)[1:,:2] for line in lines])
    delta=seg_b-seg_a
    t=((xy-seg_a)*delta).sum(1)/np.maximum((delta*delta).sum(1),1.e-12)
    nearest=seg_a+t.clip(0,1)[:,None]*delta
    j=int(np.linalg.norm(nearest-xy,axis=1).argmin())
    p=nearest[j]
    distance=np.linalg.norm(xy-p)
    inside=area.covers(Point(*xy))
    normal=(xy-p)/max(distance,1.e-9)*(1 if inside else -1)
    arc=float(cache.centerline.project([Point(*xy)])[0])
    route=cache.centerline.interpolate(np.array([arc]),as_array=True)[0]
    lateral=float((xy-route[:2])@np.array([-np.sin(route[2]),np.cos(route[2])]))
    return np.array([*xy,ego.heading,*p,*normal,distance*(1 if inside else -1),*seg_a[j],*seg_b[j],arc,lateral,route[2]],dtype=np.float64)


def process(group):
    arrays=[]
    for i,row in group:
        for attempt in range(3):
            try:
                cache=get_cache(row)
                frames,_=sim.read_case(row)
                aux=observations(frames[:4])[-1]
                ids=sim.CANDIDATES.candidate_ids(aux,row['uid'])
                values=sim.native.vectorized_labels(cache,ids,'v2.2')
                check=int(row['uid'][:8],16)%len(ids)
                singleton=sim.native.native_labels(cache,ids[check],'v2.2','TRAIN',frames[3]['log_name'],frames[3]['token'])
                error=float(np.max(np.abs(values[check]-singleton)))
                if error>1.e-9:raise ValueError('Synthetic native scores disagree with the singleton reference')
                geom=describe(cache)
                if not np.isfinite(geom).all() or not np.isfinite(values).all():raise ValueError('Nonfinite map or score')
                arrays.append((i,ids,values,geom,error))
                break
            except OSError as err:
                if err.errno not in (errno.ESTALE,errno.EIO,errno.EAGAIN,errno.ETIMEDOUT) or attempt==2:raise
                time.sleep(.15*2**attempt)
    return {k:np.stack(x) for k,x in zip(('ix','ids','values','map_geometry','native_error'),zip(*arrays),strict=True)}


def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def blocks(rows):
    by_parent={}
    for i,r in enumerate(rows):by_parent.setdefault(r['origin'],[]).append((i,r))
    parents=sorted(by_parent,key=lambda t:hashlib.sha256(('simscale-scoring/'+t).encode()).digest())
    ordered=[item for t in parents for item in by_parent[t]]
    return [ordered[i:i+16] for i in range(0,len(rows),16)]


def run(args):
    OUT.mkdir(parents=True,exist_ok=True)
    folder=OUT/'blocks'
    folder.mkdir(exist_ok=True)
    rows=json.loads(PANEL.read_bytes())['rows']
    batch=blocks(rows)
    meta={'panel_sha256':checksum(PANEL),'sources':{str(p):checksum(p) for p in [Path(__file__).resolve(),
                Path(sim.__file__),Path(sim.native.__file__)]},'labels':list(V2_FIELDS),
          'replay':'teacher-recorded reactive traffic replayed for alternative candidates, no human overrides'}
    seal=OUT/'seal.json'
    if seal.exists() and json.loads(seal.read_bytes())!=meta:raise ValueError('Changed synthetic metric extraction')
    if not seal.exists():atomic_json(seal,meta)
    end=min(args.end if args.end is not None else len(batch),len(batch))
    pending=[]
    for i in range(args.start,end):
        path=folder/f'block-{i:04d}.npz'
        receipt=path.with_suffix('.json')
        if receipt.exists():
            r=json.loads(receipt.read_bytes())
            if r['indices']!=[x[0] for x in batch[i]] or r['sha256']!=checksum(path):
                raise ValueError('Changed synthetic block')
        else:pending.append((i,batch[i]))
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers,len(pending)),mp_context=mp.get_context('fork'),initializer=sim.init) as pool:
            for (i,g),values in zip(pending,pool.map(process,[b for _,b in pending]),strict=True):
                path=folder/f'block-{i:04d}.npz'
                tmp=path.with_suffix('.pending.npz')
                np.savez_compressed(tmp,**values)
                tmp.replace(path)
                atomic_json(path.with_suffix('.json'),{'indices':[x[0] for x in g],'sha256':checksum(path)})
                if i%10==0:print(i+1,end,flush=True)
    atomic_json(OUT/f'part-{args.start:04d}-{end:04d}.json',{'status':'PASS','start':args.start,'end':end,'rows':sum(len(b) for b in batch[args.start:end])})


def merge():
    rows=json.loads(PANEL.read_bytes())['rows']
    batch=blocks(rows)
    data={}
    for i,g in enumerate(batch):
        path=OUT/'blocks'/f'block-{i:04d}.npz'
        receipt=json.loads(path.with_suffix('.json').read_bytes())
        if receipt['sha256']!=checksum(path):raise ValueError('Unverified native training block')
        with np.load(path) as z:
            if not np.array_equal(z['ix'],[x[0] for x in g]):raise ValueError('Unexpected row order')
            for k in z.files:data.setdefault(k,[]).append(z[k])
    data={k:np.concatenate(p) for k,p in data.items()}
    order=np.argsort(data['ix'])
    if not np.array_equal(data['ix'][order],np.arange(len(rows))):raise ValueError('Synthetic coverage mismatch')
    payload={k:v[order] for k,v in data.items()}
    payload.update(uid=np.array([r['uid']for r in rows]),parent=np.array([r['origin']for r in rows]))
    out=OUT/'labels.npz'
    temp=out.with_suffix('.pending.npz')
    np.savez_compressed(temp,**payload)
    temp.replace(out)
    atomic_json(OUT/'PASS.json',{'status':'PASS','rows':len(rows),'parents':len(set(payload['parent'])),
                'native_singleton_checks':len(rows),'max_abs_error':float(payload['native_error'].max()),'sha256':checksum(out),
                'map_fields':['rear_x','rear_y','heading','boundary_x','boundary_y','inward_normal_x','inward_normal_y',
                              'signed_clearance_m','segment_ax','segment_ay','segment_bx','segment_by','route_s','route_lateral','route_heading']})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','merge'))
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    p.add_argument('--workers',type=int,default=36)
    a=p.parse_args()
    run(a) if a.action=='run' else merge()
