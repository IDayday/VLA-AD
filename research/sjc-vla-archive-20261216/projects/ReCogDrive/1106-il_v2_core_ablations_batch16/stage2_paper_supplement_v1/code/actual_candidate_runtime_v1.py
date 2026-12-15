"""Raw-input actual-G controls, with exact declared candidate noise streams.

The per-execution routes finish G once for all candidates and directly return
the selected existing plan. The fixed-S0 control preserves the earlier policy.
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'code'))
from native_reference_runtime import Runtime as NativeRuntime,payload


class Runtime(NativeRuntime):
    def __init__(self,entry,base_sampling=False,count=33,per_execution=False):
        import torch
        super().__init__(entry)
        assert not self.base and self.model is None
        from b13_common import ref
        assert ref(entry['scorer']['path'])==entry['scorer']
        saved=torch.load(entry['scorer']['path'],map_location='cpu',weights_only=False)
        self.parts['attention'].load_state_dict(saved['attention']);self.parts['heads'].load_state_dict(saved['heads'])
        self.base_sampling=base_sampling;self.per_execution=per_execution;self.active_noise=0
        self.force_scalar=False;self.capture_candidates=False;self.last_actual_plans=None
        self.count=count;self.independent_context_collapse=bool(base_sampling)
        assert base_sampling or count==33
        if base_sampling:
            self.constant_delta=torch.zeros((1,count,384),device='cuda')
            self.multi_delta=lambda mean:__import__('numpy').zeros((self.count,384),__import__('numpy').float32)
            # All Base candidates have exactly the same condition. Reusing its
            # linear K/V projection is algebraic sharing, not an A/G prefix.
            for name,module in self.head.model.named_modules():
                if not hasattr(module,'to_k') or not hasattr(module,'to_v'):continue
                for part in ['to_k','to_v']:
                    layer=getattr(module,part);original=layer.forward
                    def collapsed(x,_original=original):
                        if self.independent_context_collapse and x.ndim==3 and x.shape[1]==2800 and x.shape[0]>1:
                            return _original(x[:1]).expand(x.shape[0],-1,-1)
                        return _original(x)
                    layer.forward=collapsed
        modules=[self.backbone,self.head,self.parts,self.image_backbone]
        self.weight_versions=[(p,p._version) for module in modules for p in module.parameters()]

    def draw(self,token,number=0):
        import torch
        n=self.active_noise if self.per_execution else number
        if not self.base_sampling:return self.original_noise(token,n)
        indices=[n]+[1000003+32*n+k-1 for k in range(1,self.count)]
        return torch.stack([self.original_noise(token,index) for index in indices],1)

    def chain(self,head,z,aux,draws,cache,cache_enabled):
        import torch
        from b10_driver_teacher import conditions
        B=len(z)
        if self.force_scalar and B>1:
            # Exact scalar fallback; the Base branch may keep the one shared
            # condition projection across its independent noise trajectories.
            plans=[];hits=0
            cache.begin(cache_enabled)
            for k in range(B):
                condition=z[:1] if self.base_sampling else z[k:k+1]
                if not self.base_sampling:cache.begin(cache_enabled)
                one=draws if draws.ndim==3 else draws[:,k]
                x=one[0:1].clone();_,his,ego=conditions(head,condition,aux[:1])
                for j in range(5):
                    t=head.make_timesteps(1,head.ddim_t[j],z.device);index=head.make_timesteps(1,j,z.device)
                    mean,logvar,_=head.p_mean_variance(x,t,index,condition,his,ego,False)
                    std=torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head,'eval_min_sampling_denoising_std',.0001))
                    x=mean+std*one[j+1:j+2]
                    if j==4:x=x.clamp(-getattr(head,'final_action_clip_value',1.),getattr(head,'final_action_clip_value',1.))
                plans.append(head.denorm_odo(x));hits+=cache.hits
                if not self.base_sampling:cache.end()
            if self.base_sampling:hits=cache.hits
            cache.end();result=torch.cat(plans)
            if self.capture_candidates:self.last_actual_plans=result.detach().cpu()
            return result,hits
        if draws.ndim==3:
            initial=draws[0:1].expand(B,-1,-1)
            increments=[draws[j+1:j+2] for j in range(5)]
        else:
            assert draws.shape==(6,B,8,3)
            initial=draws[0];increments=[draws[j+1] for j in range(5)]
        x=initial.clone();_,his,ego=conditions(head,z,aux.expand(B,-1));cache.begin(cache_enabled)
        for j in range(5):
            t=head.make_timesteps(B,head.ddim_t[j],z.device);index=head.make_timesteps(B,j,z.device)
            mean,logvar,_=head.p_mean_variance(x,t,index,z,his,ego,False)
            std=torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head,'eval_min_sampling_denoising_std',.0001))
            x=mean+std*increments[j]
            if j==4:x=x.clamp(-getattr(head,'final_action_clip_value',1.),getattr(head,'final_action_clip_value',1.))
        plan=head.denorm_odo(x);hits=cache.hits;cache.end()
        if self.capture_candidates and B>1:self.last_actual_plans=plan.detach().cpu()
        return plan,hits

    def run(self,value,variant='fast_cached',keep=False,output_noise=0):
        import b11_e2e_runtime as native
        old_noise,old_chain=native.noise,native.chain
        self.original_noise=old_noise;self.active_noise=output_noise;self.capture_candidates=keep
        native.noise=self.draw;native.chain=self.chain
        try:
            # The normal controls choose using the currently generated plans;
            # parent output_noise=0 returns that existing selected plan directly.
            result=super().run(value,variant=variant,keep=keep,
                               output_noise=0 if self.per_execution else output_noise)
        finally:native.noise,native.chain=old_noise,old_chain
        result.update(current_output_noise=output_noise,reselect_each_noise=self.per_execution,
                      candidate_noise_source='independent_Base_streams' if self.base_sampling else 'same_noise_across_repair_experts',
                      scorer=self.entry['scorer'],no_A_loaded=True,
                      zero_intervention=self.base_sampling,
                      identical_Base_condition_KV_shared=self.base_sampling and self.independent_context_collapse)
        return result

    def set_count(self,count):
        import torch
        assert self.base_sampling and count in [2,4,8,16,33]
        self.count=count;self.constant_delta=torch.zeros((1,count,384),device='cuda')
