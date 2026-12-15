"""Audited original objectives, full native head scope, exact pre-projector data."""
from native_common_v1 import *
import copy,dataclasses,types

def digest(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def head():
    import torch
    from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner,GRPOConfig
    d=read(B13/'stage4_v2/behavior_teacher/COMPLETE.json');source=torch.load(d['weights']['path'],map_location='cpu',weights_only=False)
    cfg=copy.deepcopy(source['config']);cfg.grpo=False;cfg.tune_projector=True;cfg.tune_diffusion_model=True
    model=ReCogDriveDiffusionPlanner(cfg).cuda().float();model.load_state_dict(source['state'],strict=True)
    for k,v in dataclasses.asdict(GRPOConfig()).items():
        if k not in ['metric_cache_path','reference_policy_checkpoint','scorer_config']:setattr(model,k,v)
    assert model.feature_encoder.weight.requires_grad and not any(p.requires_grad for p in model.eta.parameters())
    return model

class Reader:
    def __init__(self):
        import numpy as np
        self.gt=np.load(ROOT/'cache/REAL_GT.npy',mmap_mode='r');self.cases=read(W/'1028-drivor_trajectory_selection_batch8/stage2/manifests/CASES.json')['cases']
    def one(self,row):
        import torch,numpy as np
        if row['domain']=='REAL':
            case=self.cases[row['global_index']];assert case['token']==row['token']
            a=np.load(W/'1027-route_information_diagnosis_batch7/cache/hidden_native_v1/cases'/case['token']/'final.npy',mmap_mode='r')
            h=torch.from_numpy(a.copy()).view(torch.bfloat16).float()
            path=case['cache']['path'];old='/mnt/sjc_workspace/ReCogDrive/'
            if path.startswith(old):path=str(W/path[len(old):])
            cached=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            mask=cached['attention_mask'].flatten().bool().numpy().copy();aux=cached['aux'].float().flatten().numpy().copy()
            gt=np.array(self.gt[row['global_index']],copy=True)
        else:
            folder=B13/'stage5_synthetic_rl/native_recipe/inputs/synthetic/cases'/hashlib.sha256(row['sample_id'].encode()).hexdigest()[:24]
            d=read(folder/'COMPLETE.json');a=np.load(d['hidden']['path'],mmap_mode='r');tensor=torch.from_numpy(a.copy())
            h=tensor.view(torch.bfloat16).float() if a.dtype==np.uint16 else tensor.float()
            with np.load(d['small']['path']) as z:mask=z['mask'].copy();aux=z['aux'].copy();gt=z['GT'].copy()
        assert h.shape==(2800,1536),(row.get('identity'),h.shape)
        return h,torch.from_numpy(aux.copy()).float(),torch.from_numpy(gt).float()
    def batch(self,rows):
        import torch
        v=[self.one(r) for r in rows]
        return tuple(torch.stack([r[k] for r in v]).pin_memory() for k in range(3))

def reward_init():
    setup('reward/'+str(os.getpid()),'v2');sys.path.insert(0,str(B13/'code'))
    import b13_common;b13_common.TASKROOT=ROOT
    import b13_v2_metric
    b13_v2_metric.initialize()

def reward_group(job):
    import numpy as np,pickle,lzma
    row=job['row'];plans=job['trajectories']
    if row['domain']=='REAL':
        import b13_v2_metric
        scores=b13_v2_metric.score(dict(case=row['v2_case'],records=[dict(arm=str(k),noise=0,trajectory=p) for k,p in enumerate(plans)]))
        # Conditional marginal: exact current-scene incoming and outgoing EC,
        # with original IL S0 neighbours frozen. Not a joint policy score.
        return [dict(score=(r['selection_objective']/100.),NC=r['components']['no_at_fault_collisions']) for r in scores]
    from navsim.common.dataclasses import Trajectory
    from navsim.common.enums import SceneFrameType
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores
    from nv2_common import sampling
    import b13_v2_metric,pandas as pd
    p=row['v2_cache']
    with lzma.open(p,'rb') as f:cache=pickle.load(f)
    assert cache.scene_type==SceneFrameType.SYNTHETIC and cache.human_trajectory is None
    result=[]
    for plan in plans:
        frame,states=pdm_score(cache,Trajectory(np.asarray(plan,np.float32)),sampling(),b13_v2_metric.SIM,b13_v2_metric.SCORER,b13_v2_metric.TRAFFIC)
        record=frame.iloc[0].to_dict();record['two_frame_extended_comfort']=float('nan')
        score=float(compute_final_scores(pd.DataFrame([record])).iloc[0]['score']);assert np.isfinite(score)
        result.append(dict(score=score,NC=float(record['no_at_fault_collisions']),synthetic_isolated_support=True))
    return result

class Objective:
    """Construct an nn.Module lazily, keeping CPU reward workers torch-free."""
    @staticmethod
    def create(kind,pool=None):
        import torch
        from torch import nn
        from transformers.feature_extraction_utils import BatchFeature
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.head=head();self.details={};self.initial_digest=digest(self.head)
                if kind=='GRPO':
                    self.head.old_policy=copy.deepcopy(self.head).eval().requires_grad_(False)
                    self.reference_hash=digest(self.head.old_policy)
                    def reward(_,trajectories,tokens,cache):
                        rows=self.rows;assert tokens==[r['identity'] for r in rows for _ in range(8)]
                        plans=trajectories.detach().float().cpu().numpy()
                        futures=[pool.submit(reward_group,dict(row=r,trajectories=plans[j*8:(j+1)*8])) for j,r in enumerate(rows)]
                        result=[[v['score'] for v in f.result(timeout=1800)] for f in futures]
                        value=torch.tensor(result,device=trajectories.device,dtype=trajectories.dtype)
                        assert value.shape==(len(rows),8) and torch.isfinite(value).all()
                        self.details=dict(reward=float(value.mean()),reward_SD=float(value.float().std(1).mean()),ties=float((value.max(1).values==value.min(1).values).float().mean()),rewards=result)
                        return value.flatten().detach()
                    self.head.reward_fn=types.MethodType(reward,self.head)
            def forward(self,h,aux,gt,rows):
                inputs=BatchFeature(data=dict(his_traj=aux[:,:12],status_feature=aux[:,12:20],action=gt))
                if kind=='SFT':
                    value=self.head(h,inputs);self.details=dict(native_noise_MSE=float(value['loss'].detach()))
                else:
                    self.rows=rows;self.head.old_policy.eval()
                    self.head.metric_cache_loader=types.SimpleNamespace(metric_cache_paths={r['identity']:(r['v2_case']['cache'] if r['domain']=='REAL' else r['v2_cache']) for r in rows})
                    value=self.head.forward_grpo(h,inputs,[r['identity'] for r in rows],sample_time=8,bc_coeff=.1)
                    self.details.update(policy_loss=float(value['policy_loss'].detach()),BC=float(value['bc_loss'].detach()))
                return value['loss']
            def actor_state(self):return {k:v.detach().cpu() for k,v in self.head.state_dict().items() if not k.startswith('old_policy.')}
            def verify(self):
                if kind=='GRPO':assert digest(self.head.old_policy)==self.reference_hash
        return Model()
