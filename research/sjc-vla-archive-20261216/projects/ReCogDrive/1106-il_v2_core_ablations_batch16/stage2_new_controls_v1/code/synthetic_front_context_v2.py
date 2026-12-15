"""Frozen main Nav1 current-front scoring memory, independent of IL VLM generation."""
from s215_common_v1 import *
import argparse

def load_visual():
    setup('synthetic_front_visual','native')
    import torch
    from omegaconf import OmegaConf
    from navsim.agents.drivoR.drivor_model import DrivoRModel
    cfg=OmegaConf.load(DR/'navsim/planning/script/config/common/agent/drivoR.yaml').config
    cfg.image_backbone.model_weights=str(DR/'weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors')
    cfg.lidar_backbone.model_weights=cfg.image_backbone.model_weights
    assert not cfg.image_backbone.focus_front_cam
    model=DrivoRModel(cfg);path=DR/'model_weight/drivor_Nav1_25epochs.pth'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)['state_dict']
    model.load_state_dict({k.removeprefix('agent._drivor_model.'):v for k,v in checkpoint.items()},strict=True)
    model=model.cuda().eval().requires_grad_(False);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return model,cfg,ref(path)

def inputs(row,cfg):
    from synthetic_pickle_compat_v1 import load_frames
    from navsim.common.dataclasses import AgentInput,SensorConfig
    from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
    frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in load_frames(row.get('raw_path',row.get('output_pkl')))]
    assert frames[3]['token']==row['token']
    sensors=SensorConfig(cam_f0=[3],cam_b0=[],cam_l0=[],cam_l1=[],cam_l2=[],cam_r0=[],cam_r1=[],cam_r2=[],lidar_pc=[])
    agent=AgentInput.from_scene_dict_list(frames[:4],Path(row.get('sensor_root','/mnt/data/navsim/generator_sensor_blobs')),4,sensors)
    return DrivoRFeatureBuilder(cfg).compute_features(agent)

def worker(a):
    model,cfg,weights=load_visual();import torch,numpy as np
    from synthetic_cache_v1 import source_rows
    rows,source=source_rows(argparse.Namespace(domain='SimScale',scope='DSW' if a.scope=='DSW' else 'formal'))
    if a.scope=='DSW':rows=rows[:1]
    if a.scope=='real16':rows=rows[:64]
    selected=list(range(len(rows)))[a.rank::a.world];results=[]
    for n,index in enumerate(selected):
        row=rows[index];folder=ROOT/'synthetic_front_context_v1'/a.scope/'cases'/row['token']
        if (folder/'COMPLETE.json').exists():continue
        material=inputs(row,cfg);image=material['image'].cuda()[None];ego=material['ego_status'][-1].cuda()[None]
        assert image.shape[:3]==(1,1,3) and ego.shape==(1,11)
        with torch.inference_mode():
            scene=model.image_backbone(image,model.scene_embeds[:,:1]);encoded=model.hist_encoding(ego)[:,None]
            parity=None
            if a.scope=='DSW':
                four=model.image_backbone(image.expand(-1,4,-1,-1,-1),model.scene_embeds)
                parity=float(abs(scene-four[:,:16]).max());assert parity<2e-4
        assert scene.shape==(1,16,256) and encoded.shape==(1,1,256)
        folder.mkdir(parents=True,exist_ok=True);path=folder/'CONTEXT.npz';assert not path.exists()
        np.savez(path,scene=scene[0].cpu().numpy(),ego=encoded[0].cpu().numpy(),ego11=ego[0].cpu().numpy())
        save(folder/'COMPLETE.json',dict(status='COMPLETE_FROZEN_NAV1_SYNTHETIC_FRONT_CONTEXT',index=index,token=row['token'],
            raw=row['raw'],weights=weights,arrays=ref(path),current_front_only=True,ego_encoded_exactly_once=True,
            single_front_vs_four_batched_first_camera_error=parity,engineering_only=a.scope!='formal',source=ref(source)))
        results.append(ref(folder/'COMPLETE.json'));progress(n+1,len(selected),'synthetic_frozen_front_scene_encoding')
    save(ROOT/'synthetic_front_context_v1'/a.scope/f'rank{a.rank:02d}.json',dict(status='COMPLETE_SYNTHETIC_FRONT_CONTEXT_RANK',
        rank=a.rank,world=a.world,scenes=len(selected),outputs=results,weights=weights))
    print('SYNTHETIC_FRONT_CONTEXT_RANK_READY',a.scope,a.rank,len(selected),flush=True)

def child_environment(device):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1')
    env.pop('COMPUTE_POOL_RUN_DIR',None)
    return env

def launch(a):
    import subprocess
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16
    if a.scope=='formal':assert read(ROOT/'synthetic_front_context_v1/real16/ACCEPTANCE.json')['status'].startswith('PASS')
    folder=ROOT/'synthetic_front_context_v1'/a.scope/'launch_progress_v2';folder.mkdir(parents=True,exist_ok=False);jobs=[]
    try:
        for rank,device in enumerate(devices):
            completed=ROOT/'synthetic_front_context_v1'/a.scope/f'rank{rank:02d}.json'
            if completed.exists():
                assert read(completed)['world']==16;continue
            log=(folder/f'rank{rank:02d}.log').open('x')
            cmd=[sys.executable,'-u','-B',str(Path(__file__)),'worker','--scope',a.scope,'--rank',str(rank),'--world','16']
            jobs.append((subprocess.Popen(cmd,env=child_environment(device),stdout=log,stderr=subprocess.STDOUT),log))
        while any(p.poll() is None for p,_ in jobs):
            assert all(p.poll() in [None,0] for p,_ in jobs),[p.poll() for p,_ in jobs]
            progress(sum(p.poll()==0 for p,_ in jobs),16,'synthetic_front_visual_processes');time.sleep(15)
        assert all(p.returncode==0 for p,_ in jobs)
        save(folder/'COMPLETE.json',dict(status='COMPLETE_SYNTHETIC_FRONT_CONTEXT_ACTUAL16',world=16,
            actual_processes_started=len(jobs),reused_completed_ranks=16-len(jobs)))
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,log in jobs:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()

def accept(a):
    import numpy as np
    from synthetic_cache_v1 import source_rows
    rows,source=source_rows(argparse.Namespace(domain='SimScale',scope='formal'));rows=rows[:64] if a.scope=='real16' else rows
    folder=ROOT/'synthetic_front_context_v1'/a.scope;weights=[]
    for rank in range(16):
        d=read(folder/f'rank{rank:02d}.json');assert d['world']==16;weights.append(d['weights'])
    assert all(w==weights[0] for w in weights)
    refs=[];dsw=read(ROOT/'synthetic_front_context_v1/DSW/rank00.json');pilot=read(dsw['outputs'][0]['path']);parity=[]
    for index,row in enumerate(rows):
        path=folder/'cases'/row['token']/'COMPLETE.json';d=read(path);assert d['index']==index and d['raw']==row['raw']
        assert d['current_front_only'] and d['ego_encoded_exactly_once'];z=np.load(d['arrays']['path'])
        assert z['scene'].shape==(16,256) and z['ego'].shape==(1,256) and np.isfinite(z['scene']).all() and np.isfinite(z['ego']).all()
        if row['token']==pilot['token']:
            prior=np.load(pilot['arrays']['path']);err=float(abs(z['scene']-prior['scene']).max());ee=float(abs(z['ego']-prior['ego']).max())
            assert err<2e-4 and ee<1e-6;parity.append(dict(token=row['token'],scene_error=err,ego_error=ee))
        refs.append(ref(path))
    assert parity,'Original DSW source must be included in the first actual16 fixture'
    save(folder/'ACCEPTANCE.json',dict(status='PASS_FROZEN_MAIN_NAV1_FRONT_SYNTHETIC_CONTEXT_ACTUAL16',
        scope=a.scope,scenes=len(rows),records=refs,weights=weights[0],source=ref(source),world=16,
        current_front_only=True,geometry_and_command_from_official_current_ego_feature=True,DSW_parity=parity))
    print('SYNTHETIC_FRONT_CONTEXT_SCIENTIFIC_ACCEPTED',a.scope,len(rows),flush=True)

def pack(a):
    import numpy as np
    from synthetic_cache_v1 import source_rows
    rows,source=source_rows(argparse.Namespace(domain='SimScale',scope='formal'))
    context=read(ROOT/'synthetic_front_context_v1/formal/ACCEPTANCE.json');feedback=read(ROOT/'synthetic_feedback_v1/SimScale/COMPLETE.json')
    assert context['scenes']==feedback['scenes']==len(rows)
    n=len(rows);assert 0<n<=8192
    parent=ROOT/'S217_score_aux/inputs_v1';parent.mkdir(parents=True,exist_ok=False)
    scenes=np.empty((n,16,256),np.float32);egos=np.empty((n,1,256),np.float32);trajectories=np.empty((n,33,8,3),np.float32)
    labels=np.empty((n,33,6),np.float32);valid=np.empty(labels.shape,bool);tokens=[]
    for index,row in enumerate(rows):
        token=row['token'];tokens.append(token)
        c=read(ROOT/'synthetic_front_context_v1/formal/cases'/token/'COMPLETE.json');cz=np.load(c['arrays']['path'])
        g=read(ROOT/'synthetic_generation_v1/formal/SimScale/cases'/token/'COMPLETE.json');gz=np.load(g['arrays']['path'])
        f=read(ROOT/'synthetic_feedback_v1/SimScale/cases'/token/'COMPLETE.json');fz=np.load(f['arrays']['path'])
        assert c['raw']==g['raw']==row['raw'];scenes[index]=cz['scene'];egos[index]=cz['ego'];trajectories[index]=gz['A3_prediction_S0']
        valid[index]=fz['valid'].all(1);labels[index]=np.where(valid[index],fz['components'].mean(1),np.nan)
        if index%128==0:progress(index+1,n,'S217_pack_frozen_current_IL_auxiliary_inputs')
    path=parent/'SYN_EXTRA.npz';np.savez(path,scene=scenes,ego=egos,trajectory=trajectories,components=labels,valid=valid,tokens=np.asarray(tokens))
    train=np.asarray(read(NV/'resources/DATA.json')['indices']['TRAIN']);real=np.random.default_rng(20261027+217).choice(train,n,replace=False)
    p=parent/'REAL_EXTRA_INDICES.npy';np.save(p,real)
    save(parent/'COMPLETE.json',dict(status='READY_MATCHED_REAL_AND_SYNTHETIC_F_EXTRA_INPUTS',scenes=n,
        synthetic=ref(path),real_extra_indices=ref(p),real_selection='TRAIN uniform without replacement, fixed independent RNG 20261027+217',
        no_TUNE_TEST_sources=True,synthetic_valid_per_head=valid.sum((0,1)).tolist(),
        real_extra_uses_identical_candidate_head_valid_mask_distribution=True,
        frozen_main_A3=read(B16/'resources/NEW_BASELINE.json')['auxiliary'],visual_weights=context['weights'],
        extra_batch=16,extra_slots_per_epoch=int(np.ceil(n/16)),epochs=4,beta=.25,
        real_original_exposure_unchanged=85813,main_updates_unchanged=5364,
        no_extra_ranking_or_A3_training=True,source=ref(source),feedback=ref(ROOT/'synthetic_feedback_v1/SimScale/COMPLETE.json')))
    print('S217_MATCHED_EXTRA_TRAIN_INPUTS_READY',n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','launch','accept','pack']);p.add_argument('--scope',choices=['DSW','real16','formal'],default='formal')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();globals()[a.action](a)
