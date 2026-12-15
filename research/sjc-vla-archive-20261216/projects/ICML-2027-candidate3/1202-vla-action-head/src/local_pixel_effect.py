"""Cross actual local visual content with projection geometry while keeping the global scene unchanged."""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch.nn import functional as F

from action_head import HeadConfig
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha
from spatial_vlm import corridor_points,sampling_grid
from spatial_vlm_formal import CELLS,LOOKUP
from spatial_vlm_full_data import ObservationBank
from spatial_vlm_geometry import SpatialGeometryHead
from spatial_vlm_head import SpatialFrame

CONFIG=ROOT/'configs/spatial_vlm-formal-v1/policy-specs.json'
PANEL=ROOT/'evidence/native/tune-panels/dev.json'
SEEDS=(1202,1203,1204)
FITS=('projected','command')
READS=('projected','command')
CONTENTS=('real','mean','shifted')
MASKS=('original','common')


def policy_name(fit,seed,geom,content,mask):
    return f'{fit}-s{seed}--{geom}-{content}-{mask}'


class LocalEvidence(SpatialGeometryHead):
    def fine_scores(self,spatial,summary,aux,ids):
        if self.content=='real' and self.visibility=='original':
            return super().fine_scores(spatial,summary,aux,ids)
        slots,features,camera=spatial
        cmd=self.poses[ids]
        exe=self.tracker(aux[:,16],aux[:,18],ids)
        motion=torch.cat([self.geometry_features(cmd),self.geometry_features(exe)],dim=-1)
        action=self.action_embed(motion.flatten(2))
        seen=self.norm1(action+self.cross1(action,slots,slots,need_weights=False)[0])
        positions=self.patch_pos.permute(0,3,1,2).contiguous()
        if self.content=='mean':
            features=positions+(features-positions).mean((-2,-1),keepdim=True)
        elif self.content=='shifted':
            features=positions+(features-positions).roll(features.shape[-1]//2,dims=-1)
        supplied=exe if self.read_geometry=='projected' else cmd
        if self.visibility=='original':
            visual=self.spatial_read(seen,features,camera,supplied)
        else:
            points,visible=sampling_grid(corridor_points(supplied),camera)
            _,other=sampling_grid(corridor_points(cmd if self.read_geometry=='projected' else exe),camera)
            visible=(visible&other).flatten(2,3)
            readout=F.grid_sample(features,points.flatten(2,3),align_corners=False).permute(0,2,3,1)
            keys=self.local_key(readout)
            logit=(self.local_query(seen)[:,:,None]*keys).sum(-1).float()/keys.shape[-1]**.5
            weight=logit.masked_fill(~visible,-1e4).softmax(-1)*visible
            visual=(self.local_value(readout)*weight[...,None]).sum(2)
        seen=self.local_norm(seen+visual)
        return self.fine(torch.cat([seen,summary[:,None].expand(-1,ids.shape[1],-1)],-1))


def rank_work(a):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0');source=ObservationBank(ROOT/'cache/spatial_vlm-full-v1/TUNE','TUNE')
    subset=read(PANEL)['tokens']
    from vlm_adapt_data import Panel
    original=Panel('TUNE-dev')
    if original.tokens!=subset:raise ValueError('Development panel ordering changed')
    shards=[original.local_rows(4,r) for r in range(4)]
    batches=[s[i:i+16] for s in shards for i in range(0,len(s),16)]
    assigned=batches[a.rank::a.world]
    if a.fixture:assigned=assigned[:1]
    ids=np.concatenate(assigned)
    tokens=[subset[i] for i in ids];rows=[source.source.position[t] for t in tokens]
    grid,cam=source.read(rows);path=ROOT/'cache/corpus-v1/TUNE'
    prefix=np.load(path/'prefix.npy',mmap_mode='r')[rows];aux=np.load(path/'aux.npy',mmap_mode='r')[rows]
    vf,vp,vc,va=(torch.from_numpy(x).to(device) for x in (grid,prefix,cam,aux))
    config=read(CONFIG);fits={p['name']:p for p in config['policies']}
    answers={}
    with torch.inference_mode():
        for mode,seed in itertools.product(FITS,SEEDS):
            spec=fits[f'spatial_vlm-{mode}-s{seed}'];m=spec['members'][0];weight=Path(m['weights'])
            if sha(weight)!=m['sha256']:raise ValueError('Different model snapshot')
            saved=torch.load(weight,map_location='cpu',weights_only=True)
            model=LocalEvidence(HeadConfig(**saved['head_config']),CELLS,LOOKUP,device,mode)
            model.load_state_dict(saved['model']);model.eval()
            start=0
            for batch in assigned:
                i=slice(start,start+len(batch));start+=len(batch)
                frame=SpatialFrame(vp[i],vf[i],vc[i]);state=va[i]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    spatial,summary,coarse=model.scene(frame,state)
                    priority=model.coarse_value(coarse,.025)
                    candidates=model.shortlist(priority,state,64)
                    prior=F.log_softmax(coarse[:,:,0].float(),-1).gather(1,candidates)
                    coarse_u=coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,candidates)
                    for geom,texture,mask in itertools.product(READS,CONTENTS,MASKS):
                        model.read_geometry=geom;model.content=texture;model.visibility=mask
                        fine=model.fine_scores(spatial,summary,state,candidates).float().sigmoid()[:,:,8:].mean(-1)
                        u=.75*fine+.25*coarse_u+.025*prior
                        selected=candidates.gather(1,u.argmax(-1,keepdim=True))[:,0]
                        key=policy_name(mode,seed,geom,texture,mask)
                        answers.setdefault(key,[]).extend(selected.cpu().tolist())
            exact=policy_name(mode,seed,mode,'real','original')
            origin=ROOT/'runs/spatial_vlm-full-v1'/mode/f'seed-{seed}'/f'epoch-{m["epoch"]:03d}.npz'
            with np.load(origin) as z:
                lookup={t:i for i,t in enumerate(z['token'])}
                if list(z['action_id'][[lookup[t] for t in tokens]])!=answers[exact]:
                    raise ValueError(f'Unmodified causal decision mismatch {mode}/{seed}')
            del model
    p=a.out/f'rank-{a.rank:02d}.npz';tmp=p.with_suffix('.pending.npz')
    np.savez_compressed(tmp,indices=ids,token=tokens,**{k:np.array(v,dtype=np.int16) for k,v in answers.items()});tmp.replace(p)


def launch(a):
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world:raise ValueError('Device binding mismatch')
    jobs=[]
    for rank,dev in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    errors=[]
    for child,log in jobs:errors.append(child.wait());log.close()
    if any(errors):raise RuntimeError(f'Failed local-content inference {errors}')
    bins=[np.load(a.out/f'rank-{i:02d}.npz') for i in range(a.world)]
    names=[k for k in bins[0].files if k not in ('token','indices')]
    if len(names)!=72 or any(z.files!=bins[0].files for z in bins):raise ValueError('Expected all real-content and geometry controls')
    try:
        all_rows=np.concatenate([z['indices'] for z in bins]);order=np.argsort(all_rows)
        tokens=np.concatenate([z['token'] for z in bins])[order]
        if not a.fixture and list(tokens)!=read(PANEL)['tokens']:raise ValueError('Population mismatch')
        from tracking_geometry import load_vocabulary
        words=load_vocabulary();spec=[]
        for name in names:
            ids=np.concatenate([z[name] for z in bins])[order]
            if not a.fixture:
                with np.load(ROOT/'runs/local-pixel-dsw/rank-00.npz') as old:
                    if not np.array_equal(old[name],ids[old['indices']]):raise ValueError(f'Different DSW decisions for {name}')
            path=a.out/(name+'.npz');np.savez_compressed(path,token=tokens,action_id=ids,poses=words[ids])
            spec.append({'name':name,'path':str(path),'interval':.1})
        atomic_json(a.out/'policies.json',{'policies':spec})
        atomic_json(a.out/'PASS.json',{'status':'PASS','rows':len(tokens),'runs':len(names),'specs':sha(CONFIG),
                    'real_branch_parity_per_model':len(tokens),'local_evidence_intervention_only':True})
    finally:
        for z in bins:z.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--rank',type=int)
    p.add_argument('--world',type=int,default=16);p.add_argument('--fixture',action='store_true')
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is None:launch(a)
    else:rank_work(a)
