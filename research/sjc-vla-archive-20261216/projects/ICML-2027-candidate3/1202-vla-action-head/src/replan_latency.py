"""Measure fully executed latency of four fixed policies from decoded, standard sensor requests."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
import numpy as np
import torch
from credit_inertia import Tracker
from credit_inertia_agentinput import model_inputs,tracker_state,OVERLAP_STEPS
from credit_inertia_agentinput_export import requests,load_request
from hidden_plan_train import Head,STRENGTH,SEEDS
from hidden_plan_assess import RUN,OUT
from pack_labels import atomic_json
from policy_credit_features import encode as actor_features
from policy_credit_panel import PANEL
from policy_credit_train import motion_features
from residual_panel import ROOT,read,sha
from spatial_synthetic_features import project_grid
from spatial_vlm import SpatialEncoder
from spatial_vlm_formal import FrozenSpatialPolicy
from spatial_vlm_head import SpatialFrame
from tracking_geometry import activate_runtime
from vlm_prefix import ReCogDrivePrefix,configure_runtime

MODES=('base','online','request','student')


def grid_layout(image,tiles):
    h,w=image.shape[:2];area=tiles-1
    return min([(r,area//r) for r in range(1,area+1) if area%r==0],key=lambda k:abs(w/h-k[1]/k[0]))


class Engine:
    def __init__(self,root):
        activate_runtime('v2.2',root);configure_runtime(root);self.prefix=ReCogDrivePrefix()
        self.actor=FrozenSpatialPolicy(read(PANEL)['model'],'cuda:0');self.tr=Tracker();self.net=[];self.motion=torch.as_tensor(motion_features(),device='cuda:0')
        self.alpha=read(OUT/'selection.json')['choices']['soft_row-ensemble']['alpha']
        for seed in SEEDS[:3]:
            ck=RUN/f'soft_row-s{seed}'/'head.pt'
            net=Head().to('cuda:0').eval();net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['model']);self.net.append(net)

    def scene(self,entry):
        hold=[]
        def hook(_m,_a,v):
            x=v.last_hidden_state
            hold.append(project_grid(x,grid_layout(entry.rgb,len(x))))
        h=self.prefix.model.vision_model.register_forward_hook(hook)
        try:z=self.prefix.encode(entry.rgb,entry.history)
        finally:h.remove()
        if len(hold)!=1:raise ValueError('Expected one image tower pass')
        p,g,c,x=[torch.as_tensor(v[None],device='cuda:0') for v in (z['prefix'],hold[0],entry.calibration,z['aux'])]
        return SpatialFrame(p,g,c),x

    def current(self,entry,student=False):
        frame,x=self.scene(entry)
        if student:
            ids,q,feat,orig=actor_features(self.actor,frame,x)
            vals=[]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for net in self.net:vals.append(net(feat,self.motion[ids],x).sigmoid())
            q=q+STRENGTH*self.alpha*torch.stack(vals).mean(0)
            return int(ids[0,q[0].argmax()]),ids[0].cpu().numpy(),q[0].cpu().numpy()
        # The original standalone planner computes all three per-candidate fine utilities and selects one command.
        ids,q,_,winner=actor_features(self.actor,frame,x)
        return int(winner[0]),ids[0].cpu().numpy(),q[0].cpu().numpy()

    def choose(self,mode,now,old,local,cached):
        best,ids,q=self.current(now,student=mode=='student')
        if mode in ('base','student') or old is None:return best
        current=self.tr.run(tracker_state(local[-1]),self.tr.vocabulary[ids])
        if mode=='request':
            previous=self.current(old)[0]
            before=self.tr.run(tracker_state(local[-2],prior=True),self.tr.vocabulary[previous:previous+1])
        else:before=cached
        ec=self.tr.comfort_matrix(before,current,OVERLAP_STEPS)[0]
        beta=.005 if mode=='request' else .01
        return int(ids[(q.astype(float)+beta*np.log(.01+.99*ec)).argmax()])


@torch.inference_mode()
def rank_job(a,allrows):
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'))
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    engine=Engine(a.out/f'runtime-{a.rank:02d}');scope=np.array_split(np.arange(len(allrows)),a.world)[a.rank]
    if a.fixture:scope=scope[:2]
    measured=[];counts=[];actions=[];tokens=[];equivalent=False
    for j,i in enumerate(scope):
        agent,_=load_request(allrows[i]);now,prev,state=model_inputs(agent)
        if prev is None:raise ValueError('Timing comparison requires the earlier advertised image')
        if j==0:
            frame,x=engine.scene(now);direct=SpatialEncoder('cuda:0');grid,_=direct.encode(now.rgb)
            np.testing.assert_array_equal(frame.grid[0].cpu().numpy(),grid)
            _,_,_,b=actor_features(engine.actor,frame,x);baseline,_=engine.actor.decide(frame,x)
            torch.testing.assert_close(b,baseline,rtol=0,atol=0);equivalent=True;del direct
        predecessor=engine.current(prev)[0]
        cached=engine.tr.run(tracker_state(state[-2],prior=True),engine.tr.vocabulary[predecessor:predecessor+1])
        if j==0:
            for mode in MODES:engine.choose(mode,now,prev,state,cached)
        dt={};picked={}
        for mode in np.roll(MODES,-int(i)%len(MODES)):
            torch.cuda.synchronize();begin=time.perf_counter()
            picked[mode]=engine.choose(mode,now,prev,state,cached)
            torch.cuda.synchronize();dt[mode]=time.perf_counter()-begin
        measured.append([dt[k] for k in MODES]);actions.append([picked[k] for k in MODES]);tokens.append(allrows[i]['token'])
        counts.append([1,1,2,1])
    p=a.out/f'rank-{a.rank:02d}.npz';np.savez_compressed(p,token=tokens,seconds=measured,action=actions,image_passes=counts,index=scope)
    atomic_json(p.with_suffix('.json'),{'status':'PASS','rank':a.rank,'world':a.world,'rows':len(scope),'source':sha(p),'real_grid_and_command_match':equivalent,
              'hardware':torch.cuda.get_device_name(0),'peak_gpu_bytes':int(torch.cuda.max_memory_allocated()),'code':sha(Path(__file__))})


def run(a):
    row=requests('TRAIN-audit');a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:return rank_job(a,row)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world:raise ValueError('GPU rank count mismatch')
    children=[]
    for r,d in enumerate(devices):
        log=(a.out/f'worker-{r:02d}.log').open('a');children.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                         env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,log in children:codes.append(p.wait());log.close()
    if any(codes):raise RuntimeError(f'Driving latency runs failed {codes}')
    times=[];ids=[]
    for i in range(a.world):
        p=a.out/f'rank-{i:02d}.npz';r=read(p.with_suffix('.json'))
        if sha(p)!=r['source'] or not r['real_grid_and_command_match']:raise ValueError('Missing endpoint validation')
        with np.load(p) as z:times.extend(z['seconds']);ids.extend(z['index'])
    if not a.fixture and ids!=list(range(128)):raise ValueError('Incomplete timing data')
    x=np.asarray(times)*1000
    stats={m:{'median_ms':float(np.median(x[:,j])),'p95_ms':float(np.quantile(x[:,j],.95)),'mean_ms':float(x[:,j].mean())} for j,m in enumerate(MODES)}
    atomic_json(a.out/'PASS.json',{'status':'PASS','modes':list(MODES),'rows':len(x),'world':a.world,'fixture':a.fixture,'hardware':r['hardware'],
                         'timing':stats,'protocol':sha(ROOT/'notes/latency-protocol.md'),'warmup_per_rank':'one pass per mode before recording'})
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int)
    p.add_argument('--fixture',action='store_true');a=p.parse_args();a.out=a.out.resolve();run(a)
