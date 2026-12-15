"""Raw-image S210/S211 and native-prefix S212 deployment implementations.

S210 executes Base A3 without any critic. S211 chooses using all A3 queries,
then executes that same A3 branch. S212 scores original-G x3 and executes G5;
only original-G x3 may be reused, never the learned A3 state.
"""
from pathlib import Path
import importlib.util
import io
import math
import sys

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
X=B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
sys.path[:0]=[str(X/'code'),str(B16/'code')]
spec=importlib.util.spec_from_file_location('B16S2_accepted_main_for_preview',X/'code/runtime_perf.py')
main_runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(main_runtime)
from actual_candidate_runtime_v1 import Runtime as NativeActual,payload


class Runtime:
    def __init__(self,entry,mode,reuse_native_prefix=True):
        import torch
        assert mode in ['A_BASE','A_SELECTED','G_PREFIX3']
        self.mode=mode;self.entry=entry;self.reuse_native_prefix=reuse_native_prefix
        if mode=='G_PREFIX3':
            self.core=NativeActual(entry,base_sampling=False,count=33,per_execution=False)
        else:
            self.core=main_runtime.Runtime(dict(entry,Base_only=mode=='A_BASE'))
            if mode=='A_BASE':
                from b13_v1_core import make_model
                from affine_kv import AffineKV
                from b13_common import read,ref
                assert ref(entry['auxiliary']['path'])==entry['auxiliary']
                self.core.model=make_model(self.core.cfg).cuda().eval()
                saved=torch.load(entry['auxiliary']['path'],map_location='cpu',weights_only=False)
                self.core.model.bridge.load_state_dict(saved['bridge']);self.core.model.requires_grad_(False)
                self.core.proxy_cache=AffineKV(self.core.model.head)
                self.core.parameter_counts['auxiliary']=sum(p.numel() for p in self.core.model.parameters())
                self.core.weight_versions += [(p,p._version) for p in self.core.model.parameters()]
        self.pool=self.core.pool;self.last=None

    def native_steps(self,z,aux,draws,count=3,initial=None,start=0):
        import torch
        from b10_driver_teacher import conditions
        c=self.core;head=c.head;B=len(z)
        x=draws[0:1].expand(B,-1,-1).clone() if initial is None else initial
        _,his,ego=conditions(head,z,aux.expand(B,-1))
        c.head_cache.begin(True)
        for j in range(start,start+count):
            t=head.make_timesteps(B,head.ddim_t[j],z.device);index=head.make_timesteps(B,j,z.device)
            mean,logvar,_=head.p_mean_variance(x,t,index,z,his,ego,False)
            std=torch.exp(.5*logvar).to(z.dtype).clamp_min(getattr(head,'eval_min_sampling_denoising_std',.0001))
            x=mean+std*draws[j+1:j+2]
        hits=c.head_cache.hits;c.head_cache.end()
        return x,hits

    def run(self,value,variant='affine',keep=False,output_noise=0):
        import numpy as np
        import torch
        from PIL import Image
        from model.utils.internvl_preprocess import load_image
        from b11_e2e_runtime import Trace,observations,prepare_vlm,noise,chain
        from b8s2_model_v1 import KEYS
        c=self.core;c.fast_enabled=True;c.affine_enabled=variant.startswith('affine')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        trace=Trace();c.active_trace=trace
        with torch.no_grad():
            with trace.host('preprocessing'):
                front=Image.open(io.BytesIO(value['jpeg'][0])).convert('RGB')
                features,aux,ego=observations(value['case'])
            future=c.pool.submit(c.visual_features,value,front,ego,trace) if self.mode!='A_BASE' else None
            with trace.host('preprocessing'):
                pixels=load_image(np.asarray(front),max_num=12)
                host,flags=prepare_vlm(c.backbone,features,pixels);aux=aux.pin_memory()
            with trace.device('input_transfer'):
                inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux=aux.cuda(non_blocking=True)
            with trace.device('recogdrive_vlm'):
                hidden=c.backbone.model(**inputs,image_flags=flags,use_cache=False,
                    output_hidden_states=False,return_dict=True).logits.float()
                z=c.head.feature_encoder(hidden)
            mask=inputs['attention_mask'].bool();draws=noise(value['case']['token'])
            choice=torch.zeros((),device='cuda',dtype=torch.long);scores=None;logits=None
            scene=None;native_ego=None;q=None;x3=None;hits=0
            with trace.device('expert_construction'):
                delta=torch.zeros((1,1,384),device='cuda') if self.mode=='A_BASE' else c.constant_delta
                assert delta is not None and delta.shape[1]==(1 if self.mode=='A_BASE' else 33)
            if self.mode!='G_PREFIX3':
                if hasattr(c.proxy_cache,'set_context'):
                    c.proxy_cache.set_context(mask,delta);c.proxy_cache.affine=c.affine_enabled
                with trace.device('candidate_behavior'):
                    c.proxy_cache.begin(True)
                    predicted=c.model(dict(z=z,mask=mask,aux=aux,delta=delta,probe=draws[None]))['trajectory']
                    hits+=c.proxy_cache.hits;c.proxy_cache.end()
                    if self.mode=='A_SELECTED':q=c.parts['position'](predicted.flatten(-2))
            else:
                with trace.device('candidate_behavior'):
                    edited=z+mask[0][None,:,None].float()*delta[0,:,None]
                    x3,extra=self.native_steps(edited,aux,draws);hits+=extra
                    material=c.head.denorm_odo(x3.clamp(-1.,1.))
                    q=c.parts['position'](material[None].flatten(-2))
            if future is not None:
                scene,native_ego,ready=future.result();torch.cuda.current_stream().wait_event(ready)
                with trace.device('joint_scoring'):
                    h=c.parts['attention'](q,scene)+native_ego
                    logits=torch.stack([c.parts['heads'][key](h).squeeze(-1) for key in KEYS],-1)
                    nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
                    scores=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([
                        ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
                    choice=scores[0].argmax()
            with trace.device('final_action'):
                selected=delta.index_select(1,choice.reshape(1))
                if self.mode in ['A_BASE','A_SELECTED']:
                    if output_noise==0:final=predicted[0].index_select(0,choice.reshape(1))
                    else:
                        if hasattr(c.proxy_cache,'set_context'):
                            c.proxy_cache.set_context(mask,selected)
                            # A single selected nonzero branch is already edited.
                            # The factorization assumes candidate0 is unedited;
                            # applying its bias again here would double the edit.
                            c.proxy_cache.affine=False
                        c.proxy_cache.begin(True)
                        final=c.model(dict(z=z,mask=mask,aux=aux,delta=selected,
                            probe=noise(value['case']['token'],output_noise)[None]))['trajectory'][0]
                        hits+=c.proxy_cache.hits;c.proxy_cache.end()
                else:
                    branch=z+mask[:,:,None].float()*selected
                    if self.reuse_native_prefix and output_noise==0:
                        end,extra=self.native_steps(branch,aux,draws,count=2,
                            initial=x3.index_select(0,choice.reshape(1)),start=3)
                        final=c.head.denorm_odo(end.clamp(-getattr(c.head,'final_action_clip_value',1.),
                                                           getattr(c.head,'final_action_clip_value',1.)))
                        hits+=extra
                    else:
                        final,extra=chain(c.head,branch,aux,draws if output_noise==0 else noise(value['case']['token'],output_noise),c.head_cache,True)
                        hits+=extra
            with trace.device('output_transfer'):result=final[0].cpu().numpy()
            metrics=trace.finish();c.active_trace=None
            metrics.update(index=value['case']['index'],variant=variant,mode=self.mode,
                parameter_counts=c.parameter_counts,choice=int(choice),storage_read_ms=value['storage_read_ms'],
                cross_KV_cache_hits=hits,trajectory=result.tolist(),candidates=delta.shape[1],
                current_output_noise=output_noise,original_G_final_calls=0 if self.mode!='G_PREFIX3' else 2 if self.reuse_native_prefix and output_noise==0 else 5,
                actual_original_G_prefix_reused=self.mode=='G_PREFIX3' and self.reuse_native_prefix and output_noise==0,
                learned_A_never_reused_as_original_G_prefix=True,
                selection_runs_online=self.mode!='A_BASE',S0_choice_fixed_for_S1_S4=True)
            if keep:
                self.last=dict(z=z.cpu(),mask=mask.cpu(),aux=aux.cpu(),delta=delta.cpu(),
                    q=None if q is None else q.cpu(),scores=None if scores is None else scores.cpu(),
                    component_logits=None if logits is None else logits.cpu(),
                    x3=None if x3 is None else x3.cpu())
            assert all(p._version==v and p.grad is None for p,v in c.weight_versions)
            return metrics
