from base import *
import copy, sys, time, pickle
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import hydra.utils as hyu
from annotate import load_images, load_sample, load_model, text_tasks, CAMERAS
from prepare import local_trajectory
from annotate_prefetch import generate
from alpamayo2_super.models.utils import fuse_traj_tokens

def inputs(row,full=False):
    if row['group']=='A':
        d,paths=load_sample(row,B/'work/input')
        if not full:
            for key in ['ego_future_xyz','ego_future_rot']:
                d[key]=d[key][:,:,:40].contiguous()
            d['ego_future_tvals']=d['ego_future_tvals'][:40]
        return d,paths
    assert not full
    raw=(SIM/'navsim_logs'/row['partition']/row['file']).read_bytes()
    assert sha(raw)==row['source_sha']
    fs=pickle.loads(raw)[:12]
    assert fs[3]['log_token']==row['token'] and len(fs)==12
    obs=[]
    for f in fs[:4]:
        k=np.asarray(f['cams']['CAM_F0']['cam_intrinsic'])
        paths=[str(SIM/'sensor_blobs'/row['partition']/f['cams'][c]['data_path']) for c in CAMERAS.values()]
        obs.append((paths,k[0,0],k[0,2],k[1,2],int(f['timestamp'])))
    im,stamps,paths=load_images(obs,3)
    ts=np.array([f['timestamp'] for f in fs])
    offsets=np.arange(-15,41)*100000
    assert (np.diff(ts)==500000).all() and ts[-1]-ts[3]==4000000
    tr=local_trajectory(ts,np.array([f['ego2global_translation'] for f in fs]),np.array([f['ego2global_rotation'] for f in fs]),ts[3],offsets=offsets)
    assert tr.shape==(56,7) and np.isfinite(tr).all()
    xyz=torch.from_numpy(tr[:,:3])[None,None]
    rot=torch.from_numpy(Rotation.from_quat(tr[:,3:]).as_matrix().astype(np.float32))[None,None]
    t=torch.from_numpy(offsets.astype(np.float32)/1e6)
    return dict(image_frames=im,camera_indices=torch.tensor(list(CAMERAS)),
        absolute_timestamps=torch.tensor([stamps]*len(CAMERAS),dtype=torch.int64),
        ego_t0=torch.tensor([stamps[-1]]),ego_t0_frame_idx=torch.tensor([3]),
        ego_history_xyz=xyz[:,:,:16],ego_history_rot=rot[:,:,:16],ego_history_tvals=t[:16],
        ego_future_xyz=xyz[:,:,16:],ego_future_rot=rot[:,:,16:],ego_future_tvals=t[16:]),paths

def prep(model,row,full=False):
    start=time.monotonic()
    sample,paths=inputs(row,full)
    condition=text_tasks.summarize_auto_labeling_conditioning(sample)
    assert condition['history_trajectory_steps']==16 and condition['camera_frame_count']==4
    assert not condition['future_camera_frames_consumed']
    assert condition['future_trajectory_steps']==(64 if full else 40)
    assert condition['future_trajectory_time_range_s']==[0.1,6.4 if full else 4.0]
    data=text_tasks.prepare_text_generation_inputs(sample,model.config,model.tokenizer,task='auto_labeling')
    ids=data['tokenized_data']['input_ids']
    assert (ids==model.config.traj_ids['future_pad']).sum()==(128 if full else 80)
    return data,condition,paths,time.monotonic()-start

def adapt(model):
    assert model.config.tokens_per_future_traj==128
    cfg=copy.deepcopy(model.config.future_traj_tokenizer_cfg)
    assert cfg['action_space_cfg']['n_waypoints']==64 and cfg['action_space_cfg']['dt']==0.1
    cfg['action_space_cfg']['n_waypoints']=40
    model.config.tokens_per_future_traj=80
    model.config.future_traj_tokenizer_cfg=cfg
    model.future_traj_tokenizer=hyu.instantiate(cfg,load_weights=False)

def check(a,b):
    return {k:a[k]==b[k] for k in ['coc','raw_text','seed','conditioning','camera_ids','camera_paths_by_frame']}
def emit(model,r,payload):
    t=time.monotonic()
    try:
        d=generate(model,dict(token=r['token'],group=r['group'],parent=r['parent']),payload)
    except ValueError as exc:
        return dict(token=r['token'],group=r['group'],error=str(exc),conditioning=payload[1],seconds=time.monotonic()-t)
    assert set(d['coc'])==set(text_tasks.COT_AUTO_LABELING_KEYS) and d['coc']['chain_of_causation'].strip()
    return dict(**d,seconds=time.monotonic()-t,cpu_seconds=payload[-1])
def worker(mode,rank=0,world=1):
    torch.set_num_threads(1)
    t=time.monotonic()
    meta=read(REC/'freeze.json')
    for f,h in meta['sha256'].items():assert sha((DATA/f).read_bytes())==h
    smoke=read(DATA/'smoke.json')
    root=WORK/mode
    root.mkdir(exist_ok=True)
    log=root/f'rank-{rank:02d}.json'
    rows=smoke if mode=='smoke' else read(DATA/'roster.json')[rank::world]
    def state(phase,n=0,failed=0,**kwargs):
        info=dict(rank=rank,phase=phase,n=n,failed=failed,total=len(rows),elapsed=time.monotonic()-t,**kwargs)
        dump(log,info)
        if phase!='labeling' or n%10==0: print(info)
    state('loading')
    model=load_model()
    state('loaded')
    if mode=='smoke':
        r=smoke[0]
        ref=read(DATA/'a64.json')[r['token']]
        old=emit(model,r,prep(model,r,True))
        comparison=check(old,ref)
        dump(REC/'replay64.json',dict(compare=comparison,replay=old))
        print('original 6.4s',comparison)
        assert all(comparison.values()),comparison
    adapt(model)
    if mode!='smoke':
        r=smoke[rank%len(smoke)]
        actual=emit(model,r,prep(model,r))
        comp=check(actual,read(WORK/'smoke'/(r['token']+'.json')))
        dump(root/f'parity-{rank:02d}.json',dict(token=r['token'],checks=comp))
        assert all(comp.values()),comp
    state('labeling')
    bad=0
    with ThreadPoolExecutor(max_workers=1) as ex:
        pending=ex.submit(prep,model,rows[0])
        for i,r in enumerate(rows):
            value=pending.result()
            if i+1<len(rows):pending=ex.submit(prep,model,rows[i+1])
            path=root/(r['token']+'.json')
            if path.exists():
                d=read(path)
                assert d['token']==r['token'] and d['conditioning']==value[1]
            else:
                d=emit(model,r,value)
                dump(path,d)
            bad+=int('error' in d)
            state('labeling',i+1,bad)
            if mode=='smoke':
                print(r['group'],r['token'],round(d['seconds'],2),'ok' if 'coc' in d else d['error'])
                assert not bad
    state('complete',len(rows),bad,peak_gib=torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    worker(sys.argv[1],*map(int,sys.argv[2:]))
