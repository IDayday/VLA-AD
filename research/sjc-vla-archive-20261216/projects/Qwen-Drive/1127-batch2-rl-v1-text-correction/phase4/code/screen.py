"""Approximate prefix-shared text proposal screening; official replay is required for every accepted pair."""
from copy import deepcopy
from dataclasses import asdict
import lzma,pickle,time
from pathlib import Path
from state import DATA,WORK3,SEEDS,MAIN_SEED,case,original,read,write
from criteria import evaluate

def infer_batch(folder,gpu):
    import torch
    from inference import load_scene
    from audit import input_signature,signature
    cfg=read(folder/'batch.json');t=cfg['token'];c=case(t);old=original(c)
    inputs_scene,identity=load_scene(c['query'])
    assert identity==old['input']
    policy=gpu(); model=policy.model; v=model.vlm
    start=time.monotonic()
    with torch.inference_mode():
        raw=policy.prepare(inputs_scene); fingerprint=input_signature(raw)
        assert fingerprint==old['processed_input_sha256']
        inputs={k:x.to(model.device) if torch.is_tensor(x) else x for k,x in raw.items()}
        ids=inputs['input_ids'];n=ids.shape[1]; grid=inputs['image_grid_thw']
        anchor=model._rope_positions(ids,grid)[:,:,-1]
        # The official input-only prefix, cached only for this batch in memory.
        pref=v(input_ids=ids,pixel_values=inputs['pixel_values'],image_grid_thw=grid,mm_token_type_ids=model._modality_ids(ids),use_cache=True,logits_to_keep=1).past_key_values
        deltas=v.model.rope_deltas.clone() if getattr(v.model,'rope_deltas',None) is not None else None
        proc=model.processor;prefix=old['assistant_text'][:-len(old['reasoning'])]
        seeds=sorted(SEEDS);assert seeds==list(range(seeds[0],seeds[0]+3))
        base_noise=model.config.noise_init_std*model._initial_noise(3,model.config.num_future_points,seeds[0],ids.device)
        for i,seed in enumerate(seeds):assert signature(base_noise[i:i+1])==original(c,seed)['expert_noise_sha256']
        out={}
        for opt in cfg['options']:
            key=opt['key'];text=opt['text'];full=prefix+text
            content=proc.tokenizer.encode(full,add_special_tokens=False)
            assert proc.tokenizer.decode(content,skip_special_tokens=False,clean_up_tokenization_spaces=False)==full
            closed=content+[proc.im_end_id]+list(proc.newline_ids)
            cache=deepcopy(pref)
            if deltas is not None:v.model.rope_deltas=deltas
            # Tokenwise prefill and a parallel causal suffix can differ at bfloat16 precision.
            v(input_ids=torch.tensor([closed],device=ids.device),past_key_values=cache,
              cache_position=torch.arange(n,n+len(closed),device=ids.device),use_cache=True,logits_to_keep=1)
            assert cache.get_seq_length()==n+len(closed)
            kvcache=model._scene_cache(cache)
            plan=model._plan_from_cache(kvcache,anchor+len(closed),inputs,3,model.config.num_inference_steps,seeds[0])
            out[key]={str(seed):plan[i,4:40:5].tolist() for i,seed in enumerate(seeds)}
            del cache,kvcache,plan
    write(folder/'screen-actions.json',dict(token=t,approximate=True,runs=out,wall_s=time.monotonic()-start))
    return folder

def score_batch(folder,cpu):
    import numpy as np
    eng=cpu()
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    data=read(folder/'screen-actions.json');t=data['token'];c=case(t)
    with lzma.open(c['scoring']['cache_v1'],'rb') as f:cache=pickle.load(f)
    samp=TrajectorySampling(num_poses=8,interval_length=.5);scores={};motion={}
    collect_motion=folder.relative_to(DATA/'screen').parts[0] in ('pooled','pooled-rounds','measured-response','corner-beam','native-actions','idiom','visual-writer')
    if collect_motion:
        anchor=cache.ego_state.rear_axle
        c0=np.cos(anchor.heading);s0=np.sin(anchor.heading)
        rotation=np.array([[c0,-s0],[s0,c0]])
        origin=np.array([anchor.x,anchor.y]);ticks=np.array([10,20,30,40])
    for key,runs in data['runs'].items():
        m={}
        for s,plan in runs.items():
            outcome=pdm_score(cache,Trajectory(np.array(plan),samp),eng.sampling,eng.simulator,eng.scorer)
            m[s]={k:float(v) for k,v in asdict(outcome).items()}
            if collect_motion:
                states=eng.scorer._states[1]
                xy=(states[ticks,:2]-origin)@rotation
                yaw=(states[ticks,2]-anchor.heading+np.pi)%(2*np.pi)-np.pi
                speed=np.linalg.norm(states[ticks,:2]-states[ticks-2,:2],axis=1)*5
                motion.setdefault(key,{})[s]=np.column_stack((xy,yaw,speed)).round(6).tolist()
        scores[key]=evaluate(m,c['scores'])
    out=dict(token=t,approximate=True,results=scores)
    if collect_motion:out['executed_xy_yaw_speed_at_1_2_3_4s']=motion
    write(folder/'screen-scores.json',out)
    return folder
