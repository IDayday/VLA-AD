"""Time dense and score-ordered physical simulation under equal inputs, and validate the action for every request."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from credit_inertia_agentinput import OVERLAP_STEPS,model_inputs,tracker_state
from credit_inertia_agentinput_export import load_request,requests
from lazy_inertia import select,selfcheck
from pack_labels import atomic_json
from replan_latency import Engine
from residual_panel import ROOT,read,sha

METHODS=('dense-online','lazy-online','dense-request','lazy-request')
REG=ROOT/'notes/lazy-physical-reranking.md'


def decide(engine,name,now,old,states,cached):
    online=name.endswith('online');dense=name.startswith('dense');b=.01 if online else .005
    count=1;ntrack=0;before=cached if online else None;memo={}
    best,ids,q=engine.current(now);nowstate=tracker_state(states[-1])
    def track(js):
        nonlocal ntrack
        v=engine.tr.run(nowstate,engine.tr.vocabulary[ids[js]])
        ntrack+=len(js)
        for j,arr in zip(js,v,strict=True):memo[int(j)]=arr
        return v
    def ec(js):
        nonlocal before,count
        if before is None:
            if old is None:return np.ones(len(js),bool)
            pre=engine.current(old)[0];count+=1
            before=engine.tr.run(tracker_state(states[-2],prior=True),engine.tr.vocabulary[pre:pre+1])
        return engine.tr.comfort_matrix(before,track(js),OVERLAP_STEPS)[0]
    if old is None and not online:slot=int(q.argmax())
    elif dense:
        bit=ec(np.arange(len(ids)))
        slot=int((q.astype(float)+b*np.log(.01+.99*bit)).argmax())
    else:slot,_=select(q,b,ec,4)
    if online and slot not in memo:track(np.array([slot]))
    return int(ids[slot]),memo[slot] if online else None,count,ntrack


@torch.inference_mode()
def rank(a):
    sys.path.insert(0,str(ROOT/'cache/vlm-deps'));torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    src=requests('TRAIN-audit');indices=np.array_split(np.arange(len(src)),a.world)[a.rank]
    if a.fixture:indices=indices[:2]
    engine=Engine(a.out/f'runtime-{a.rank:02d}')
    times=[];stats=[];tokens=[];chosen=[]
    for j,idx in enumerate(indices):
        inp,_=load_request(src[idx]);now,old,states=model_inputs(inp)
        if old is None:raise ValueError('Timing requires a previous picture')
        prior=engine.current(old)[0]
        cached=engine.tr.run(tracker_state(states[-2],prior=True),engine.tr.vocabulary[prior:prior+1])
        if not j:
            for name in METHODS:decide(engine,name,now,old,states,cached)
        secs={};calls={};output={};state={}
        for name in np.roll(METHODS,-int(idx)%len(METHODS)):
            torch.cuda.synchronize();start=time.perf_counter()
            value,s,images,tracks=decide(engine,name,now,old,states,cached)
            torch.cuda.synchronize();secs[name]=time.perf_counter()-start
            output[name]=value;calls[name]=(images,tracks);state[name]=s
        for mode in ('request','online'):
            if output['dense-'+mode]!=output['lazy-'+mode]:raise ValueError('Physical subset changed the issued command')
        np.testing.assert_allclose(state['dense-online'],state['lazy-online'],atol=1e-10,rtol=0)
        times.append([secs[m] for m in METHODS]);stats.append([calls[m] for m in METHODS]);chosen.append([output[m] for m in METHODS])
        tokens.append(src[idx]['token'])
    p=a.out/f'rank-{a.rank:02d}.npz';np.savez_compressed(p,token=tokens,indices=indices,seconds=times,calls=stats,selected=chosen)
    atomic_json(p.with_suffix('.json'),{'status':'PASS','source':sha(p),'rows':len(tokens),'device':torch.cuda.get_device_name(0),
                                       'dense_and_lazy_ids_and_carried_state_equal':True})


def start(a):
    checks=selfcheck();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=a.world or len(set(devices))!=a.world or (not a.fixture and a.world!=16):
        raise ValueError('Device allocation differs from the timing specification')
    ps=[]
    for i,d in enumerate(devices):
        f=(a.out/f'log-{i:02d}.txt').open('a')
        proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)],
               env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=f,stderr=subprocess.STDOUT)
        ps.append((proc,f))
    codes=[]
    for proc,f in ps:codes.append(proc.wait());f.close()
    if any(codes):raise RuntimeError(f'Physical comparison failed {codes}')
    times=[];calls=[];indices=[]
    for i in range(a.world):
        f=a.out/f'rank-{i:02d}.npz';spec=read(f.with_suffix('.json'))
        if sha(f)!=spec['source'] or not spec['dense_and_lazy_ids_and_carried_state_equal']:raise ValueError('Invalid timing stream')
        with np.load(f) as z:times.extend(z['seconds']);calls.extend(z['calls']);indices.extend(z['indices'])
    if not a.fixture and indices!=list(range(128)):raise ValueError('Timing must cover all 128 original inputs')
    x=1000*np.asarray(times);calls=np.asarray(calls);results={}
    for j,name in enumerate(METHODS):
        results[name]={'median_ms':float(np.median(x[:,j])),'p95_ms':float(np.quantile(x[:,j],.95)),
            'within_500ms':float((x[:,j]<=500).mean()),'mean_image_passes':float(calls[:,j,0].mean()),
            'mean_current_tracks':float(calls[:,j,1].mean()),'p95_current_tracks':float(np.quantile(calls[:,j,1],.95))}
    atomic_json(a.out/'PASS.json',{'status':'PASS','observations':len(x),'world':a.world,'hardware':spec['device'],
             'uniform_and_tie_checks':checks,'dense_action_disagreements':0,'retained_tracked_state_atol':1e-10,
             'protocol':sha(REG),'source':sha(Path(__file__)),'timing':results})
    print(results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',type=int,default=16);p.add_argument('--rank',type=int)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fixture',action='store_true');a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(exist_ok=True,parents=True)
    rank(a) if a.rank is not None else start(a)
