"""Summarize paired TUNE-development mechanisms with recording-level intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from pack_labels import atomic_json
from spatial_vlm import camera_pixels, observed_camera
from spatial_vlm_shift_contract import MODES, TARGETS, read_contract
from vlm_adapt_data import Panel
from vlm_extract import file_digest


RANKS=16


def load_ranks(path,sha,keys,token_order):
    chunks={name:[] for name in keys}
    names=[]
    for rank in range(RANKS):
        data=path/f'rank-{rank:02d}.npz'
        identity=json.loads((path/f'rank-{rank:02d}.json').read_text())
        if identity['status']!='PASS' or identity['contract_sha256']!=sha or identity['archive_sha256']!=file_digest(data):
            raise ValueError('Transfer archive mismatch')
        with np.load(data,allow_pickle=False) as pack:
            names.extend(pack['token'].tolist())
            for key in keys:
                chunks[key].append(pack[key].copy())
    if len(names)!=len(set(names)) or set(names)!=set(token_order):
        raise ValueError('Incomplete scene coverage in paired transfer')
    position={token:j for j,token in enumerate(names)}
    order=[position[t] for t in token_order]
    values={}
    for key,arrays in chunks.items():
        axis=-1 if key=='choices' else -2
        values[key]=np.take(np.concatenate(arrays,axis=axis),order,axis=axis)
    return values


def paired_interval(values,cluster_ids,draws):
    n_clusters=int(cluster_ids.max()+1)
    counts=np.bincount(cluster_ids,minlength=n_clusters)
    sums=np.bincount(cluster_ids,weights=values,minlength=n_clusters)
    sampled=sums[draws].sum(1)/counts[draws].sum(1)
    return {'mean':float(values.mean()),'ci95':np.quantile(sampled,[.025,.975]).tolist()}


def summarize(values,source):
    result={}
    scores=values['metrics'][...,-1].mean(axis=-2)
    clusters,cluster_ids=np.unique([r['session'] for r in source.rows],return_inverse=True)
    draws=np.random.default_rng(12022026).integers(0,len(clusters),(4000,len(clusters)))
    for ti,target in enumerate(TARGETS):
        modes={}
        for mi,mode in enumerate(MODES):
            q=scores[ti,mi]
            a=q[0,1]-q[0,0]
            b=q[1,1]-q[1,0]
            modes[mode]={
                'cell_means_score_no_ec':q.mean(-1).tolist(),
                'change_corridor_with_source_fine_geometry':paired_interval(a,cluster_ids,draws),
                'change_corridor_with_target_fine_geometry':paired_interval(b,cluster_ids,draws),
                'equal_geometry_main_effect_of_corridor':paired_interval((a+b)/2,cluster_ids,draws),
                'corridor_by_fine_geometry_interaction':paired_interval(b-a,cluster_ids,draws),
                'fine_geometry_with_source_corridor':paired_interval(q[1,0]-q[0,0],cluster_ids,draws),
                'fine_geometry_with_target_corridor':paired_interval(q[1,1]-q[0,1],cluster_ids,draws),
                'by_seed_corridor_main_effect':((values['metrics'][ti,mi,:,1,:,:,-1]-
                                                  values['metrics'][ti,mi,:,0,:,:,-1]).mean(axis=(0,2))).tolist(),
                'action_change_rate_for_corridor':np.mean(
                    values['choices'][ti,mi,:,0]!=values['choices'][ti,mi,:,1],axis=(-1,-2)).tolist(),
            }
        pixels=values['pixels'][ti]
        common=float(pixels[...,0].sum())
        state=pixels[...,0]>0
        result[target]={'modes':modes,'pixels':{'common_visible':int(common),
            'actual_visibility_changes':int(pixels[...,1].sum()),
            'fraction_moving_at_least_one_feature_cell':float(pixels[...,2].sum()/common),
            'mean_common_displacement_px':float(pixels[...,3].sum()/common),
            'median_of_per_scene_seed_median_displacement_px':float(np.median(pixels[...,4][state])),
            'max_common_displacement_px':float(pixels[...,5].max())}}
    return result


def render(geometry,source,out):
    cases=[]
    for rank in range(RANKS):
        with np.load(geometry/f'rank-{rank:02d}.npz',allow_pickle=False) as packet:
            for offset,token in enumerate(packet['token']):
                cases.append((str(token),packet['tracks'][:,0,offset,0,:,:].copy()))
    index={token:i for i,token in enumerate(source.tokens)}
    selected=[]
    for token,tracks in sorted(cases,key=lambda pair:index[pair[0]]):
        photo,calibration=observed_camera(source.rows[index[token]])
        uv,valid,_=camera_pixels(torch.from_numpy(tracks[None,:,:,:2]),torch.from_numpy(calibration[None]))
        uv,valid=uv[0].numpy(),valid[0].numpy()
        displacement=np.linalg.norm(uv[1:]-uv[None,0],axis=-1)
        if not all(np.count_nonzero(valid[0]&mask)>=2 for mask in valid[1:]):
            continue
        if max(np.median(displacement[j,valid[0]&valid[j+1]]) for j in range(2))<=1.:
            continue
        with Image.open(photo) as image:
            canvas=image.convert('RGB')
        draw=ImageDraw.Draw(canvas)
        for color,dots,mask in zip(('#fbf3a1','#64dafa','#ff72a6'),uv,valid,strict=True):
            for i,(x,y) in enumerate(dots):
                if not mask[i]:
                    continue
                if i and mask[i-1]:
                    draw.line([tuple(dots[i-1]),(x,y)],fill=color,width=4)
                draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
        draw.rectangle((11,11,600,51),fill='#101620')
        draw.text((20,24),f'{token} | Yellow: source   Blue: slow steering   Pink: slow longitudinal',fill='white')
        name=f'spatial_vlm-shift-{token}.jpg'
        canvas.save(out/name,quality=88)
        selected.append(name)
        if len(selected)==3:
            break
    if len(selected)!=3:
        raise ValueError('Insufficient physical-track overlay cases')
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    contract,sha=read_contract()
    source=Panel('TUNE-dev')
    phases=[json.loads((d/'PASS.json').read_text()) for d in (a.scores,a.geometry)]
    if any(r['status']!='PASS' or r['rows']!=1577 or r['contract_sha256']!=sha for r in phases):
        raise ValueError('Native indicator prerequisites incomplete')
    values=load_ranks(a.scores,sha,('choices','metrics','pixels'),source.tokens)
    results=summarize(values,source)
    a.out.mkdir(parents=True,exist_ok=True)
    overlays=render(a.geometry,source,a.out)
    closed={'status':'PASS','contract_sha256':sha,'scene_count':len(source.tokens),'seeds':contract['seeds'],
            'source_recordings':6,'native_v2_excluding_two_frame_ec':True,'results':results,
            'overlay_examples':overlays,'target_state':'all native execution, PDM reference and human filter use the target controller',
            'same_default_geometry_max_error':phases[1]['max_native_default_geometry_error'],
            'same_default_metric_max_error':phases[1]['max_saved_default_metric_error']}
    atomic_json(a.out/'summary.json',closed)
    print(json.dumps(closed),flush=True)


if __name__=='__main__':
    main()
