"""Lock the original projected menu and change only the two fine geometry inputs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from spatial_vlm import camera_pixels, corridor_points
from spatial_vlm_extract import read_rank
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_full_data import CACHE_WORLD, PILOT_CACHE
from spatial_vlm_head import SpatialFrame
from spatial_vlm_shift_contract import MODES, SEEDS, TARGETS, read_contract
from vlm_adapt_data import Panel
from vlm_extract import checked_document, file_digest


def save_npz(path, **fields):
    pending = path.with_suffix('.pending.npz')
    np.savez(pending, **fields)
    pending.replace(path)


def population(rank, device):
    source = Panel('TUNE-dev')
    rows, grid, calibration, _ = read_rank(PILOT_CACHE/'TUNE-dev',source,rank,CACHE_WORLD)
    prefix, aux = source.baseline_features(rows)
    tensors = [torch.from_numpy(x).to(device) for x in (prefix,grid,calibration,aux)]
    tokens = np.asarray(source.tokens)[rows]
    return tokens, tensors


def policy_for(contract, mode, seed, device):
    return FrozenSpatialPolicy(contract['models'][mode][str(seed)],device).heads[0]


def frame_at(tensors, indices):
    p,v,c,a = tensors
    return SpatialFrame(p[indices],v[indices],c[indices]), a[indices]


@torch.inference_mode()
def menus(contract, sha, tokens, pop, rank, out, device):
    chosen = []
    selected = []
    for seed in SEEDS:
        head = policy_for(contract,'projected',seed,device)
        batches, actions = [], []
        for i in range(0,len(tokens),16):
            frame,aux=frame_at(pop,slice(i,i+16))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                ids,shortlist=head.decide(frame,aux)
            batches.append(shortlist.cpu().numpy())
            actions.append(ids.cpu().numpy())
        menu = np.concatenate(batches)
        if menu.shape != (len(tokens),64) or np.any(np.diff(np.sort(menu,axis=1),axis=1)==0):
            raise ValueError('Projected K64 candidate list is incomplete or duplicated')
        chosen.append(menu)
        selected.append(np.concatenate(actions))
    path=out/f'rank-{rank:02d}.npz'
    save_npz(path, token=tokens, menu=np.stack(chosen), projected_action=np.stack(selected))
    checked_document(out/f'rank-{rank:02d}.json',{'status':'PASS','rank':rank,'rows':len(tokens),
                     'contract_sha256':sha,'archive_sha256':file_digest(path)})
    print(f'K64: rank {rank}, {len(tokens)} scenes',flush=True)


def frozen_choice(head, context, summary, coarse, ids, feature_geometry, corridor_geometry):
    slots, features, calibration = context
    nominal = head.poses[ids]
    encoded = torch.cat((head.geometry_features(nominal),head.geometry_features(feature_geometry)),dim=-1)
    action = head.action_embed(encoded.flatten(2))
    attended = head.norm1(action+head.cross1(action,slots,slots,need_weights=False)[0])
    path = nominal if head.read_geometry=='command' else corridor_geometry
    evidence = head.spatial_read(attended,features,calibration,path)
    attended = head.local_norm(attended+evidence)
    fine = head.fine(torch.cat((attended,summary[:,None].expand(-1,ids.shape[1],-1)),dim=-1))
    base = coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,ids)
    prior = F.log_softmax(coarse[:,:,0].float(),dim=1).gather(1,ids)
    value = .75*fine[:,:,8:].float().sigmoid().mean(-1) + .25*base + .025*prior
    return ids.gather(1,value.argmax(1,keepdim=True)).squeeze(1),value


@torch.inference_mode()
def pixel_metrics(source,target,calibration):
    a,va,_=camera_pixels(corridor_points(source),calibration)
    b,vb,_=camera_pixels(corridor_points(target),calibration)
    common=va&vb
    diff=b-a
    distance=diff.norm(dim=-1)
    cell=calibration[:,26:28][:,None,None,None]/diff.new_tensor([32.,16.])
    crossing=((diff/cell).norm(dim=-1)>=1.) & common
    flattened=distance.flatten(1)
    mask=common.flatten(1)
    count=mask.sum(1)
    med=flattened.masked_fill(~mask,float('nan')).nanmedian(1).values.nan_to_num()
    maximum=flattened.masked_fill(~mask,0.).max(1).values
    return torch.stack((count,(va^vb).flatten(1).sum(1),crossing.flatten(1).sum(1),
                        (distance*common).flatten(1).sum(1),med,maximum),dim=1).cpu().numpy()


@torch.inference_mode()
def crossed(contract, sha, tokens, pop, rank, out, geometry, device):
    f=geometry/f'rank-{rank:02d}.npz'
    proof=json.loads((geometry/f'rank-{rank:02d}.json').read_text())
    if proof['contract_sha256']!=sha or proof['archive_sha256']!=file_digest(f):
        raise ValueError('Changed native execution geometry packet')
    with np.load(f,allow_pickle=False) as packed:
        if not np.array_equal(packed['token'],tokens):
            raise ValueError('Candidate and observation tokens changed')
        menu=torch.from_numpy(packed['menu']).to(device)
        tracks=torch.from_numpy(packed['tracks']).to(device)
        if tracks.shape!=(3,3,len(tokens),64,8,3):
            raise ValueError('Eight point native execution geometry must match the seed menus')
    shape=(len(TARGETS),len(MODES),2,2,len(SEEDS),len(tokens))
    outcomes=np.empty(shape,np.int64)
    pixels=np.empty((2,3,len(tokens),6),np.float32)
    for si,seed in enumerate(SEEDS):
        for mi,mode in enumerate(MODES):
            head=policy_for(contract,mode,seed,device)
            for begin in range(0,len(tokens),16):
                ix=slice(begin,begin+16)
                frame,aux=frame_at(pop,ix)
                ids=menu[si,ix]
                original=tracks[0,si,ix]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    context,summary,coarse=head.scene(frame,aux)
                    for target in range(2):
                        shifted=tracks[target+1,si,ix]
                        if mi==0:
                            pixels[target,si,ix]=pixel_metrics(original,shifted,frame.calibration)
                        for gi,features in enumerate((original,shifted)):
                            last=None
                            for pi,corridor in enumerate((original,shifted)):
                                action,logits=frozen_choice(head,context,summary,coarse,ids,features,corridor)
                                outcomes[target,mi,gi,pi,si,ix]=action.cpu().numpy()
                                if mi!=0 and last is not None and not torch.equal(last,logits):
                                    raise ValueError(f'The {mode} path switch altered a fixed visual sampling logit')
                                last=logits
    archive=out/f'rank-{rank:02d}.npz'
    save_npz(archive,token=tokens,select=outcomes,pixels=pixels)
    checked_document(out/f'rank-{rank:02d}.json',{'status':'PASS','rank':rank,'rows':len(tokens),
                     'contract_sha256':sha,'archive_sha256':file_digest(archive),
                     'negative_control_corridor_logits_bitwise_equal':True})
    print(f'Attribution: rank {rank}, {len(tokens)} scenes',flush=True)


def merge(sha,out,phase):
    expected=Panel('TUNE-dev').tokens
    seen=set()
    for rank in range(CACHE_WORLD):
        proof=json.loads((out/f'rank-{rank:02d}.json').read_text())
        p=out/f'rank-{rank:02d}.npz'
        if proof['status']!='PASS' or proof['rank']!=rank or proof['contract_sha256']!=sha or proof['archive_sha256']!=file_digest(p):
            raise ValueError('Unverified rank archive')
        with np.load(p,allow_pickle=False) as record:
            tokens=record['token'].tolist()
        if seen.intersection(tokens) or len(tokens)!=len(set(tokens)):
            raise ValueError('Duplicate token')
        seen.update(tokens)
    if seen!=set(expected):
        raise ValueError('Fixed TUNE development panel is incomplete')
    checked_document(out/'PASS.json',{'status':'PASS','phase':phase,'contract_sha256':sha,
                     'rows':len(seen),'world':CACHE_WORLD})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('menus','crossed'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--geometry',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    contract,sha=read_contract()
    if a.verify:
        merge(sha,a.out,a.phase)
        return
    rank=int(os.environ.get('LOCAL_RANK','-1'))
    if int(os.environ.get('WORLD_SIZE','0'))!=CACHE_WORLD or rank<0:
        raise ValueError('Spatial transfer uses the verified 16-card binding')
    torch.set_num_threads(1)
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    tokens,pop=population(rank,device)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.phase=='menus':
        menus(contract,sha,tokens,pop,rank,a.out,device)
    else:
        crossed(contract,sha,tokens,pop,rank,a.out,a.geometry,device)


if __name__=='__main__':
    main()
