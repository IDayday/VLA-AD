"""Load the published IL checkpoint directly; no historical head exports or features."""
from b22_common_v1 import *
import collections,pickle,types

def load_head(train=False):
    setup('original_head')
    import torch
    from model.recogdrive_agent import ReCogDriveAgent
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    source=read(ROOT/'manifests/ORIGINAL_MODELS_V1.json');assert sha(source['IL_checkpoint']['path'])==source['IL_checkpoint']['sha256']
    agent=ReCogDriveAgent(TrajectorySampling(time_horizon=4,interval_length=.5),checkpoint_path=None,vlm_path=None,
        cache_hidden_state=True,cache_mode=False,dit_type='small',vlm_size='small',sampling_method='ddim',grpo=False,train_backbone=False)
    package=torch.load(source['IL_checkpoint']['path'],map_location='cpu',weights_only=False)
    state={k.removeprefix('agent.'):v for k,v in package['state_dict'].items()};assert not any('old_policy' in k for k in state)
    agent.load_state_dict(state,strict=True);head=agent.action_head.float().cuda().eval();del package,state,agent
    assert head.ddim_t.tolist()==[80,60,40,20,0] and head.ddim_steps==5
    head.requires_grad_(False)
    if train:
        for name,param in head.named_parameters():param.requires_grad_(not name.startswith(('feature_encoder.','eta.')))
        head.config.tune_projector=False;head.config.tune_diffusion_model=True
    return head

def cached_projection_forward(module,x):
    import torch.nn.functional as F
    if x.shape[-1]==384:return x
    assert x.shape[-1]==1536;return F.linear(x,module.weight,module.bias)

def allow_projected_conditions(head):
    head.feature_encoder.forward=types.MethodType(cached_projection_forward,head.feature_encoder)

class OriginalData:
    def __init__(self):self.meta=read(ROOT/'manifests/DATA_V2.json');self.logs=collections.OrderedDict()
    def frames(self,index):
        row=self.meta['rows'][int(index)];path=row['raw_path']
        if path not in self.logs:
            with Path(path).open('rb') as f:self.logs[path]=pickle.load(f)
            if len(self.logs)>12:self.logs.popitem(last=False)
        frames=self.logs[path];j=int(row['frame_index']);assert frames[j]['token']==row['token']
        return row,frames,j
    def one(self,index,GT=False):
        import numpy as np
        row,frames,j=self.frames(index);history=frames[j-3:j+1];assert len(history)==4
        states=[{k:np.asarray(f[k]).tolist() for k in ['ego2global_translation','ego2global_rotation','ego_dynamic_state','driving_command']} for f in history]
        image=Path(row['sensor_root'])/frames[j]['cams']['CAM_F0']['data_path'];assert image.is_file()
        case=dict(index=int(index),token=row['token'],session=row['session'],raw_states=states,images=[str(image)])
        gt=None
        if GT:
            from navsim.common.dataclasses import Scene,SensorConfig
            scene=Scene.from_scene_dict_list(frames[j-3:j+9],None,4,8,SensorConfig.build_no_sensors())
            gt=np.asarray(scene.get_future_trajectory(8).poses,np.float32);assert gt.shape==(8,3) and np.isfinite(gt).all()
        return row,case,gt

class Extractor:
    def __init__(self):
        import torch
        from transformers import AutoModel
        original=AutoModel.from_pretrained
        def eager(*a,**kw):kw['use_flash_attn']=False;return original(*a,**kw)
        AutoModel.from_pretrained=eager
        from model.recogdrive_backbone import RecogDriveBackbone
        self.head=load_head();source=read(ROOT/'manifests/ORIGINAL_MODELS_V1.json')
        self.backbone=RecogDriveBackbone('internvl',source['VLM'],'cuda').eval().requires_grad_(False)
        self.backbone.model.language_model.lm_head.forward=lambda x:x
        self.versions=[(p,p._version) for module in [self.backbone,self.head] for p in module.parameters()]
    def one(self,case,base=False,profile=False):
        import torch,numpy as np
        from PIL import Image
        from model.utils.internvl_preprocess import load_image
        from b11_e2e_runtime import observations,prepare_vlm
        from b10_driver_teacher import sample_chain
        from b21_flop_counter_v4 import CounterMode
        from contextlib import nullcontext
        begin=time.perf_counter();cpu=time.process_time();image=Image.open(case['images'][0]).convert('RGB')
        features,aux,_=observations(case);pixels=load_image(np.asarray(image),max_num=12);host,flags=prepare_vlm(self.backbone,features,pixels)
        inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux=aux.cuda(non_blocking=True)
        with torch.no_grad(),(torch._dynamo.config.patch(disable=True) if profile else nullcontext()),(CounterMode() if profile else nullcontext()) as counter:
            hidden=self.backbone.model(**inputs,image_flags=flags,use_cache=True,output_hidden_states=False,return_dict=True).logits.float()
            z=self.head.feature_encoder(hidden)
        arithmetic=counter.result() if profile else None
        plans=None;G_cost=None
        if base:
            with torch.no_grad(),(torch._dynamo.config.patch(disable=True) if profile else nullcontext()),(CounterMode() if profile else nullcontext()) as gcounter:plans=sample_chain(self.head,z,aux,case['token'],noise=0)[1].cpu().numpy()
            G_cost=gcounter.result() if profile else None
        out=dict(z=z.cpu().numpy()[0],mask=inputs['attention_mask'].bool().cpu().numpy()[0],aux=aux.cpu().numpy()[0])
        assert out['z'].shape==(2800,384) and out['aux'].shape==(24,)
        assert all(np.isfinite(v).all() for v in out.values());assert all(p._version==version and p.grad is None for p,version in self.versions)
        return out,plans,dict(wall_seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu,raw_images=1,VLM_calls=1,projection_calls=1,
            Base_G5_calls=int(base),pixel_shape=list(inputs['pixel_values'].shape),token_length=int(inputs['input_ids'].shape[1]),
            frozen_prefix_FLOPs_probe=arithmetic,Base_G5_FLOPs_probe=G_cost,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
