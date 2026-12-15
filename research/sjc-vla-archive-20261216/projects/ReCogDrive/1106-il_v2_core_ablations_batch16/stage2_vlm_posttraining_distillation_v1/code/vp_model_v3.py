"""Native BF16 language backbone, FP32 update masters and exact frozen IL G5."""
from vp_common_v2 import *
import math,types,copy
import torch
from torch import nn
from torch.nn import functional as F

class LoRA(nn.Module):
    def __init__(self,base,rank,alpha):
        super().__init__();self.base=base;self.scale=alpha/rank
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):
        y=self.base(x)
        with torch.autocast('cuda',enabled=False):d=F.linear(F.linear(x.float(),self.A),self.B)*self.scale
        return (y.float()+d).to(y.dtype)

class Masters(nn.Module):
    """Per-leaf masters remain present during checkpoint recomputation."""
    def __init__(self,base):
        super().__init__();self.base=base
        items=list(base.named_parameters(recurse=False));self.names=[k for k,v in items];self.dtypes=[v.dtype for k,v in items]
        self.masters=nn.ParameterList([nn.Parameter(v.detach().float().clone()) for k,v in items])
    def forward(self,*args,**kwargs):
        replacements={k:v.to(t) for k,v,t in zip(self.names,self.masters,self.dtypes)}
        return torch.func.functional_call(self.base,replacements,args,kwargs,strict=False)

class Checkpoint(nn.Module):
    def __init__(self,base):super().__init__();self.inner=base
    def forward(self,*a,**k):
        if torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.inner,*a,use_reentrant=False,preserve_rng_state=True,**k)
        return self.inner(*a,**k)

def load_head():
    setup('head')
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner,GRPOConfig
    src=read(B13/'stage4_v2/behavior_teacher/COMPLETE.json');d=torch.load(src['weights']['path'],map_location='cpu',weights_only=False)
    config=copy.deepcopy(d['config']);config.grpo=False;config.tune_projector=True;config.tune_diffusion_model=True
    h=ReCogDriveDiffusionPlanner(config).cuda().float();h.load_state_dict(d['state'],strict=True)
    for k,v in vars(GRPOConfig()).items():
        if k not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']:setattr(h,k,v)
    return h.eval()

class Reader:
    def __init__(self):
        import numpy as np
        self.gt=np.load(NATIVE/'cache/REAL_GT.npy',mmap_mode='r')
        self.cases=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/CASES.json')['cases']
        self.bank=read(B16/'resources/NEW_BASELINE.json')['feedback']['path'];meta=read(self.bank);self.feedback=meta
        self.delta=np.load(meta['arrays']['delta'],mmap_mode='r');self.plans=np.load(meta['arrays']['trajectories'],mmap_mode='r')
        with np.load(Path(self.bank).parent/'TRAIN_ORACLE.npz') as z:self.choice={int(i):int(k) for i,k in zip(z['indices'],z['choice'])}
    def one(self,row,raw=True):
        import numpy as np
        setup('read')
        from vlm_core import raw_features
        i=row['global_index'];case=self.cases[i];assert case['token']==row['token']
        p=case['cache']['path'];p=p.replace('/mnt/sjc_workspace/ReCogDrive/',str(W)+'/')
        cached=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
        a=np.load(W/'1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases'/row['token']/'final.npy',mmap_mode='r')
        base=torch.from_numpy(a.copy()).view(torch.bfloat16).float()
        k=self.choice.get(i,0)
        return dict(row=row,features=raw_features(row) if raw else None,base=base,aux=cached['aux'].float().flatten(),mask=cached['attention_mask'].flatten().bool(),gt=torch.from_numpy(self.gt[i].copy()),teacher_k=k,
                    teacher_delta=torch.from_numpy(np.array(self.delta[i,k],copy=True)),teacher_plans=torch.from_numpy(np.array(self.plans[i,k],copy=True)))

class Model(nn.Module):
    def __init__(self,cfg,reward_pool=None):
        super().__init__();setup('model');self.cfg=cfg;self.details={};self.pool=reward_pool
        from model.recogdrive_backbone import RecogDriveBackbone
        self.backbone=RecogDriveBackbone('internvl',read(IL/'resources/MODEL.json')['VLM'],'cuda')
        self.backbone.eval().requires_grad_(False);self.backbone.model.language_model.lm_head.forward=lambda x:x
        self.head=load_head();self.head.requires_grad_(False)
        self.reference=copy.deepcopy(self.head).eval().requires_grad_(False) if cfg['kind']=='GRPO' else None
        self.initial_head=digest(self.head)
        self.head.feature_encoder.requires_grad_(True)
        if cfg['joint_head']:
            for n,p in self.head.named_parameters():p.requires_grad_(not n.startswith('eta.'))
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
        lm=self.backbone.model.language_model.model;self.adapted=[]
        if cfg['language_scope']=='LORA':
            for name,module in list(lm.named_modules()):
                if name.startswith('layers.') and isinstance(module,nn.Linear):
                    parent,leaf=name.rsplit('.',1);lm.get_submodule(parent).__setattr__(leaf,LoRA(module,cfg['lora_rank'],cfg['lora_alpha']));self.adapted.append(name)
            assert len(self.adapted)>0
        else:
            expected=sum(p.numel() for p in lm.parameters())-sum(p.numel() for p in lm.embed_tokens.parameters())
            count=0
            for name,module in list(lm.named_modules()):
                if name and not name.startswith('embed_tokens') and list(module.named_parameters(recurse=False)):
                    count+=sum(p.numel() for p in module.parameters(recurse=False))
                    parent,leaf=name.rsplit('.',1) if '.' in name else ('',name)
                    lm.get_submodule(parent).__setattr__(leaf,Masters(module));self.adapted.append(name)
            assert count==expected,(count,expected)
        for j in range(len(lm.layers)):lm.layers[j]=Checkpoint(lm.layers[j])
        self.frozen=[(p,p._version) for p in self.parameters() if not p.requires_grad]
        self.manifest=dict(language_scope=cfg['language_scope'],adapted=self.adapted,language_layers=len(lm.layers),trainable=[dict(name=n,shape=list(p.shape),parameters=p.numel(),dtype=str(p.dtype)) for n,p in self.named_parameters() if p.requires_grad],trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),original_head_digest=self.initial_head)
        if cfg['kind']=='GRPO':
            self.head.old_policy=self.reference
            native=self.reference.sample_chain
            def fixed_reference(_self,vl,his,ego,*a,**k):return native(self.reference_hidden,his,ego,*a,**k)
            self.reference.sample_chain=types.MethodType(fixed_reference,self.reference)
            def reward(_self,trajectories,tokens,cache):
                from vp_reward_v2 import reward_group
                plans=trajectories.detach().float().cpu().numpy();row=self.current_row
                values=self.pool.submit(reward_group,dict(row=row,trajectories=plans)).result(timeout=1800)
                v=torch.tensor([x['score'] for x in values],device=trajectories.device,dtype=torch.float32)
                self.details.update(reward=float(v.mean()),reward_SD=float(v.std()),rewards=v.tolist(),ties=bool(v.max()==v.min()))
                return v.detach()
            self.head.reward_fn=types.MethodType(reward,self.head)
        self.eval()
    def train(self,mode=True):
        super().train(mode);self.backbone.eval();self.head.eval()
        if self.reference is not None:self.reference.eval()
        return self
    def hidden(self,features):
        from vlm_core import prepare
        inputs,_=prepare(self.backbone,features)
        with torch.autocast('cuda',enabled=False):h=self.backbone.model(**inputs).hidden_states[-1].float()
        return h,inputs
    def trajectory(self,h,aux,token,noise=0):
        from transformers.feature_extraction_utils import BatchFeature
        with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',enabled=False):
            torch.manual_seed(seed(token,noise));torch.cuda.manual_seed_all(seed(token,noise))
            return self.head.get_action(h,BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20])),deterministic=False)['pred_traj'][0]
    def forward(self,item,noise=0):
        from transformers.feature_extraction_utils import BatchFeature
        h,inputs=self.hidden(item['features']);aux=item['aux'][None].cuda();kind=self.cfg['kind']
        self.last_hidden_error=float((h.detach()[0]-item['base'].cuda()).abs().max())
        if kind=='SFT':
            inputs=BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20],action=item['gt'][None].cuda()))
            with torch.autocast('cuda',dtype=torch.float16):loss=self.head(h,inputs)['loss']
            self.details=dict(SFT=float(loss.detach()))
        elif kind=='GRPO':
            self.reference_hidden=item['base'][None].cuda();self.current_row=item['row']
            self.head.metric_cache_loader=types.SimpleNamespace(metric_cache_paths={item['row']['identity']:str(NATIVE/'manifests/CPU_V2_REWARD_DISPATCH_V2.pkl.xz')})
            args=BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20],action=item['gt'][None].cuda()))
            with torch.autocast('cuda',dtype=torch.float16):v=self.head.forward_grpo(h,args,[item['row']['identity']],sample_time=8,bc_coeff=.1)
            loss=v['loss'];self.details.update(policy_loss=float(v['policy_loss'].detach()),BC=float(v['bc_loss'].detach()))
        else:
            z=self.head.feature_encoder(h)
            with torch.no_grad():
                # The physical feedback library already stores the applied bias.
                original=load_cached_projector(item['base'][None].cuda())
                teacher=original+item['mask'][None,:,None].cuda()*item['teacher_delta'][None,None].cuda()
            lh=F.mse_loss(z,teacher);lt=z.new_zeros(())
            if kind in ('T','HT'):
                prediction=self.trajectory(h,aux,item['row']['token'],noise)
                target=item['teacher_plans'][noise].cuda();scale=prediction.new_tensor([40.,10.])
                lt=F.smooth_l1_loss(prediction[:,:2]/scale,target[:,:2]/scale)+.1*(1-torch.cos(prediction[:,2]-target[:,2])).mean()
            loss=self.cfg['lambda_H']*lh+self.cfg['lambda_T']*lt
            self.details=dict(H=float(lh.detach()),T=float(lt.detach()),teacher_k=item['teacher_k'])
        return loss
    def optimizer_groups(self):
        groups=[]
        for prefix,lr in [('backbone.',self.cfg['language_lr']),('head.',self.cfg['head_lr'])]:
            p=[v for n,v in self.named_parameters() if n.startswith(prefix) and v.requires_grad]
            if p:groups.append(dict(params=p,lr=lr,initial_lr=lr,name=prefix))
        return groups
    def verify(self):
        assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in self.frozen)
    def actor_state(self):return {n:p.detach().cpu() for n,p in self.named_parameters() if p.requires_grad}
    def restore_actor(self,state):
        current=dict(self.named_parameters());expected={n for n,p in current.items() if p.requires_grad};assert expected==set(state)
        with torch.no_grad():
            for n,p in state.items():current[n].copy_(p)

_PROJECTOR=None
def load_cached_projector(h):
    global _PROJECTOR
    if _PROJECTOR is None:
        head=load_head();_PROJECTOR=copy.deepcopy(head.feature_encoder).eval().requires_grad_(False);del head
    with torch.no_grad():return _PROJECTOR(h)

class Reader(Reader):
    def one(self,row,raw=True):
        path=ROOT/'cache/language_inputs/cases'/row['token']/'COMPLETE.json'
        if path.exists() and raw:
            d=read(path);assert d['status']=='COMPLETE_EXACT_FROZEN_LANGUAGE_INPUT' and d['index']==row['global_index']
            item=super().one(row,raw=False);item['features']={'_language_prefix':torch.load(d['array']['path'],map_location='cpu',weights_only=True,mmap=True)};return item
        return super().one(row,raw)
class Model(Model):
    def hidden(self,features):
        if '_language_prefix' not in features:return super().hidden(features)
        inputs={k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in features['_language_prefix'].items()}
        with torch.autocast('cuda',enabled=False):h=self.backbone.model.language_model(**inputs).hidden_states[-1].float()
        return h,inputs
