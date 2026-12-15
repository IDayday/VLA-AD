"""Native action-head-only SFT/GRPO with independently rebuilt frozen inputs."""
from b22_common_v1 import *
import collections,copy,dataclasses,types
import numpy as np
import torch
from torch import nn

def digest(module):
    h=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

class Reader:
    def __init__(self,group,scope='formal',engineering=None):
        self.group=group;self.meta=read(ROOT/'manifests/DATA_V2.json')
        self.neighbors=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors'];self.arrays={}
        self.engineering=read(engineering)['artifacts'] if engineering else None
        if engineering is None:
            self.folder=ROOT/'cold_start'/group/scope;self.complete=read(self.folder/'COMPLETE.json')
            self.mapping=np.load(self.complete['mapping']['path'],mmap_mode='r')
    def one(self,index,GT=False):
        index=int(index)
        if self.engineering is not None:
            source=np.load(self.engineering[str(index)]['path'])
            data={k:np.array(source[k],copy=True) for k in ['z','mask','aux']+(['GT'] if GT else [])}
        else:
            rank,offset=map(int,self.mapping[index]);assert rank>=0
            if rank not in self.arrays:
                r=read(self.folder/f'rank{rank:03d}'/'COMPLETE.json')
                self.arrays[rank]={k:np.load(p,mmap_mode='r') for k,p in r['arrays'].items()}
            data={k:np.array(self.arrays[rank][k][offset],copy=True) for k in ['z','mask','aux']+(['GT'] if GT else [])}
        return dict(index=index,**data)
    def batch(self,ids,GT=False):
        values=[self.one(i,GT) for i in ids]
        return dict(indices=list(map(int,ids)),**{k:torch.from_numpy(np.stack([v[k] for v in values])).pin_memory()
                    for k in ['z','mask','aux']+(['GT'] if GT else [])})

def only_frozen_to_eval(head):
    # Native tune_projector=False would also set trainable action/state modules to
    # eval. Freeze the actual interface only; all trainable G modules stay train.
    head.feature_encoder.eval()
    if hasattr(head,'old_policy'):head.old_policy.eval()

class Model(nn.Module):
    def __init__(self,cfg,reader,reward_pool=None):
        super().__init__()
        from b22_original_v3 import load_head,allow_projected_conditions
        from model.recogdrive_diffusion_planner import GRPOConfig
        self.cfg=cfg;self.reader=reader;self.pool=reward_pool;self.details={};self.last_losses={}
        self.head=load_head(train=True);self.initial=digest(self.head)
        allow_projected_conditions(self.head)
        self.head.set_frozen_modules_to_eval_mode=types.MethodType(only_frozen_to_eval,self.head)
        self.reference=None;self.context=None
        if cfg['kind']=='GRPO':
            for name,value in dataclasses.asdict(GRPOConfig()).items():
                if name not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']:setattr(self.head,name,value)
            self.head.config.grpo=True
            self.head.old_policy=copy.deepcopy(self.head).eval().requires_grad_(False)
            self.reference=self.head.old_policy;allow_projected_conditions(self.reference)
            self.reference_hash=digest(self.reference)
            self.head.reward_fn=types.MethodType(self.reward,self.head)
            self._original_logprobs=self.head.get_logprobs
            self.head.get_logprobs=types.MethodType(self.instrumented_logprobs,self.head)
        self.frozen=[(p,p._version) for p in self.parameters() if not p.requires_grad]
        self.manifest=dict(original_public_head_digest=self.initial,original_model=ref(ROOT/'manifests/ORIGINAL_MODELS_V1.json'),
             trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
             resident_parameters=sum(p.numel() for p in self.parameters()),
             parameters=[dict(name=n,shape=list(p.shape),count=p.numel(),trainable=p.requires_grad) for n,p in self.named_parameters()],
             projection_frozen=True,original_VLM_frozen_and_not_resident_in_cached_G_training=True,
             no_historical_head_or_training_assets=True)
        self.train()
    def train(self,mode=True):
        super().train(mode);self.head.feature_encoder.eval()
        if self.reference is not None:self.reference.eval()
        return self
    def prepare_context(self,ids,update,snapshot_key):
        """Deduplicate actual-policy anchors once per local update; never across updates."""
        if self.cfg['kind']!='GRPO':return
        self.snapshot=f'{snapshot_key}:U{update}'
        allids=set(map(int,ids))
        for i in ids:
            for name in ['previous','following']:
                k=self.reader.neighbors[int(i)][name]
                if k is not None:allids.add(k)
        anchors=[]
        from transformers import BatchFeature
        with torch.no_grad():
            for i in sorted(allids):
                item=self.reader.one(i);row=self.reader.meta['rows'][i]
                z=torch.from_numpy(item['z'])[None].cuda();aux=torch.from_numpy(item['aux'])[None].cuda()
                seed=int(hashlib.sha256(f"{row['token']}|b22_current_anchor_v1".encode()).hexdigest()[:8],16)
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                    with torch.autocast('cuda',dtype=torch.float16):
                        _,traj=self.head.sample_chain(z,aux[:,:12],aux[:,12:20],deterministic=False)
                anchors.append(dict(row=row,trajectory=traj[0].float().cpu().numpy(),noise_key='b22_current_anchor_v1'))
        self.context={v['row']['global_index']:v for v in anchors}
        self.context_statistics=dict(snapshot=self.snapshot,unique_anchor_scenes=len(anchors),anchor_calls=len(anchors),
                                     requested_scenes=len(ids),training_sampler=True,independent_fixed_noise=True)
    def reward(self,_head,trajectories,tokens,_legacy_dummy):
        from b22_v2_cpu_v1 import reward_group
        rows=[self.reader.meta['rows'][i] for i in self.current_indices]
        assert tokens==[r['token'] for r in rows for _ in range(8)]
        plans=trajectories.detach().float().cpu().numpy();futures=[]
        self.last_reward_jobs=[]
        for j,row in enumerate(rows):
            i=row['global_index'];neighbor=self.reader.neighbors[i]
            ids={i,neighbor['previous'],neighbor['following']}-{None}
            job=dict(row=row,previous=neighbor['previous'],following=neighbor['following'],
                     snapshot=self.snapshot,noise_key='b22_current_anchor_v1',anchors=[self.context[k] for k in sorted(ids)],
                     trajectories=plans[j*8:(j+1)*8])
            futures.append(self.pool.submit(reward_group,job))
            if self.cfg.get('engineering'):self.last_reward_jobs.append(job)
        result=[f.result(timeout=1800) for f in futures]
        values=torch.tensor([v['rewards'] for v in result],device=trajectories.device,dtype=torch.float32)
        assert values.shape==(len(rows),8) and torch.isfinite(values).all()
        sd=values.std(1);adv=(values-values.mean(1,keepdim=True))/(sd[:,None]+1e-8)
        self.details=dict(reward_mean=float(values.mean()),reward_SD_mean=float(sd.mean()),
            reward_SD_min=float(sd.min()),reward_SD_max=float(sd.max()),
            reward_SD_quartiles=torch.quantile(sd,torch.tensor([.25,.5,.75],device=sd.device)).tolist(),
            zero_variance_group_fraction=float((values.max(1).values==values.min(1).values).float().mean()),
            nonzero_advantage_group_fraction=float(adv.ne(0).any(1).float().mean()),
            signal_is_opportunity_not_guaranteed_parameter_gradient=True,
            incoming_available_fraction=sum(v['incoming_available'] for v in result)/len(result),
            outgoing_available_fraction=sum(v['outgoing_available'] for v in result)/len(result),
            reward_CPU_seconds=sum(v['CPU_seconds'] for v in result),reward_groups=len(result),
            native_group_size=8,context=dict(self.context_statistics),rewards=values.tolist())
        return values.flatten().detach()
    def instrumented_logprobs(self,_head,*args,**kwargs):
        out=self._original_logprobs(*args,**kwargs)
        if self._logprob_call==0 and out.requires_grad:
            B=len(self.current_indices)
            def actual_policy_signal(gradient):
                g=gradient.detach().reshape(B,8,-1)
                self.details.update(actual_policy_logprob_gradient_group_fraction=float(g.ne(0).any(2).any(1).float().mean()),
                    actual_policy_logprob_gradient_candidate_fraction=float(g.ne(0).any(2).float().mean()),
                    policy_hook_excludes_reference_branch=True,
                    hook_is_upstream_logprob_gradient_not_net_parameter_gradient=True)
            out.register_hook(actual_policy_signal)
        self._logprob_call+=1
        return out
    def forward(self,item):
        from transformers import BatchFeature
        z=item['z'].cuda(non_blocking=True);aux=item['aux'].cuda(non_blocking=True)
        inputs=BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20],
            action=item['GT'].cuda(non_blocking=True) if 'GT' in item else torch.zeros((len(z),8,3),device=z.device)))
        with torch.autocast('cuda',dtype=torch.float16):
            if self.cfg['kind']=='SFT':
                value=self.head(z,inputs);self.details=dict(native_GT_diffusion_loss=float(value['loss'].detach()))
                self.last_losses=dict(total=value['loss'])
            else:
                self.current_indices=item['indices'];self._logprob_call=0
                dummy=ROOT/'manifests/NATIVE_REWARD_DISPATCH_V1.pkl.xz'
                self.head.metric_cache_loader=types.SimpleNamespace(metric_cache_paths={self.reader.meta['rows'][i]['token']:str(dummy) for i in self.current_indices})
                value=self.head.forward_grpo(z,inputs,[self.reader.meta['rows'][i]['token'] for i in self.current_indices],sample_time=8,bc_coeff=.1)
                self.details.update(policy_loss=float(value['policy_loss'].detach()),reference_BC_loss=float(value['bc_loss'].detach()))
                self.last_losses=dict(total=value['loss'],policy=value['policy_loss'],reference_BC=value['bc_loss'])
        return value['loss']
    def verify(self,full=False):
        assert all(not p.requires_grad and p.grad is None and p._version==v for p,v in self.frozen)
        if full and self.reference is not None:assert digest(self.reference)==self.reference_hash
    def actor_state(self):return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}
    def restore(self,state):
        named=dict(self.named_parameters());assert set(state)=={n for n,p in named.items() if p.requires_grad}
        with torch.no_grad():
            for n,v in state.items():named[n].copy_(v)
