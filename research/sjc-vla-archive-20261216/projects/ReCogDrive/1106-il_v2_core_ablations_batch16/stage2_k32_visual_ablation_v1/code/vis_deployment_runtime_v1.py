"""Raw current-front image and vehicle state; no candidate/feature caches at inference."""
from b13_common import *
import io,math
from concurrent.futures import ThreadPoolExecutor


def payload(case):
    start=time.perf_counter()
    return dict(case=case,jpeg=[Path(case['images'][0]).read_bytes()],storage_read_ms=1000*(time.perf_counter()-start))


class Runtime:
    def __init__(self,entry):
        import torch,numpy as np
        from transformers import AutoModel
        from b11_e2e_runtime import CrossKV
        from model.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
        self.visual_mode=entry['visual_mode'];self.raw_visual=None;self.vision_calls=0;self.scene_adapter=None;self.fast_enabled=False;self.affine_enabled=False;self.guard=0.;self.fallbacks=0;self.entry=entry;self.cfg=read(entry['config']['path']);self.count=int(self.cfg.get('K',8))+1;self.base=entry.get('Base_only',False);self.pool=ThreadPoolExecutor(2);self.scene_stream=torch.cuda.Stream();self.view='front';self.last=None;self.active_trace=None
        original=AutoModel.from_pretrained
        def eager(*args,**kwargs):kwargs['use_flash_attn']=False;return original(*args,**kwargs)
        AutoModel.from_pretrained=eager
        from model.recogdrive_backbone import RecogDriveBackbone
        self.backbone=RecogDriveBackbone('internvl',read(B1/'configs/repair_final_baseline.json')['vlm'],'cuda').eval().requires_grad_(False)
        self.checkpoint_backbone_parameter_count=sum(p.numel() for p in self.backbone.parameters());self.backbone.model.language_model.lm_head=torch.nn.Identity()
        source=self.cfg.get('native_head_source',str(ROOT/'stage4_v2/behavior_teacher/COMPLETE.json') if self.cfg.get('base_family')=='IL_V2' else str(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json'));proof=read(source);assert sha(proof['weights']['path'])==proof['weights']['sha256'];saved=torch.load(proof['weights']['path'],map_location='cpu',weights_only=False)
        self.head=ReCogDriveDiffusionPlanner(saved['config']);self.head.load_state_dict(saved['state'],strict=True);self.head=self.head.float().cuda().eval().requires_grad_(False);self.head_cache=CrossKV(self.head)
        if hasattr(self.backbone.model,'vision_model'):
            old=self.backbone.model.vision_model.forward
            def vision(*args,**kwargs):
                if self.active_trace is None:
                    output=old(*args,**kwargs)
                else:
                    with self.active_trace.device('recogdrive_visual'):
                        output=old(*args,**kwargs)
                self.vision_calls+=1
                if self.visual_mode=='REUSE_RCD':
                    self.raw_visual=output.last_hidden_state[:,1:].contiguous()
                return output
            self.backbone.model.vision_model.forward=vision
        self.model=None;self.parts=None;self.image_backbone=None;self.hist_encoding=None;self.scene_embeds=None;self.multi=None
        if not self.base:
            from b8s2_model_v1 import native_parts
            from b13_v1_core import make_model
            self.parts=native_parts()[0].cuda().eval().requires_grad_(False);self.hist_encoding=self.parts['ego'];saved=torch.load(entry['scorer']['path'],map_location='cpu',weights_only=False);self.parts['attention'].load_state_dict(saved['attention']);self.parts['heads'].load_state_dict(saved['heads'])
            if self.visual_mode=='REUSE_RCD':
                from vis_model_v1 import SceneAdapter
                self.scene_adapter=SceneAdapter().cuda().eval().requires_grad_(False);self.scene_adapter.load_state_dict(saved['scene_adapter'])
            self.model=make_model(self.cfg).cuda().eval();saved=torch.load(entry['auxiliary']['path'],map_location='cpu',weights_only=False);self.model.bridge.load_state_dict(saved['bridge']);self.model.requires_grad_(False);self.proxy_cache=None if self.cfg.get('auxiliary_kind')=='TOKEN_READOUT' else CrossKV(self.model.head)
            if entry.get('fixed_delta'):
                assert sha(entry['fixed_delta']['path'])==entry['fixed_delta']['sha256']
                self.fixed_shifts=np.load(entry['fixed_delta']['path'])
                assert self.fixed_shifts.shape==(self.count,384) and np.isfinite(self.fixed_shifts).all() and not self.fixed_shifts[0].any()
                self.multi=dict(methods=['centroid_D0'],static=True)
            elif self.cfg.get('source_protocol'):
                import pickle
                from b13_expert_fit import modules
                _,ops=modules();root=Path(self.cfg['source_protocol']['path']).parent;protocol=read(self.cfg['source_protocol']['path']);selection=read(root/f'library_search/v1/K{self.count-1}/BANK_SELECTION_CANONICAL.json') if self.cfg['base_family']=='IL_V2' else read(root/f'library/K{self.count-1}/{"L1" if self.cfg["lambda_fixed"]==1. else "L15"}/BANK_SELECTION.json');p=read(root/f'expert_fitting/K{self.count-1}/fold-1/COMPLETE.json');bank=pickle.loads(Path(p['artifact']['path']).read_bytes());models=[]
                for e in bank['experts']:
                    m=None
                    if 'mlp' in protocol['methods']:
                        saved=e['MLP'];m=ops.old.make_mlp(48,saved['seed'],'cpu');m.load_state_dict(saved['model']);m.eval().requires_grad_(False)
                    models.append(m)
                self.multi=dict(payload=bank,models=models,methods=protocol['methods'],slots=selection['slots'])
            elif self.cfg.get('base_family')=='IL_V2':
                from b13_il_library import Bank,BASE as IL_LIBRARY_BASE,fitfolder
                bank=Bank(self.count-1,-1)
                selection=read(IL_LIBRARY_BASE/f'K{self.count-1}/BANK_SELECTION_CANONICAL.json')
                self.multi=dict(payload=bank.payload,models=bank.models,
                    methods=['centroid_D0','mlp'],slots=selection['slots'])
                self.native_IL_sources=dict(bank=ref(fitfolder(self.count-1,-1)/'COMPLETE.json'),
                    selection=ref(IL_LIBRARY_BASE/f'K{self.count-1}/BANK_SELECTION_CANONICAL.json'))
            else:
                from b10_synthetic_assets import numeric
                self.factory,self.physics,self.program=numeric();self.factory.program_guard(self.program)
        self.constant_delta=None
        if not self.base and self.multi is not None and self.multi['methods']==['centroid_D0']:
            self.constant_delta=torch.tensor(self.multi_delta(np.zeros(384,np.float32)),device='cuda')[None]
            from affine_kv import AffineKV
            self.proxy_cache=AffineKV(self.model.head)
        modules=[self.backbone,self.head]+([] if self.base else [self.model,self.parts]+([self.scene_adapter] if self.scene_adapter is not None else []))
        self.weight_versions=[(p,p._version) for m in modules for p in m.parameters()]
        self.parameter_counts=dict(backbone_checkpoint=self.checkpoint_backbone_parameter_count,backbone_resident=sum(p.numel() for p in self.backbone.parameters()),original_action_head=sum(p.numel() for p in self.head.parameters()),auxiliary=0 if self.base else sum(p.numel() for p in self.model.parameters()),scoring_visual=0,scoring_visual_adapter=0 if self.scene_adapter is None else sum(p.numel() for p in self.scene_adapter.parameters()),scoring_parts=0 if self.base else sum(p.numel() for p in self.parts.parameters()))

    def visual_features(self,payload,front,ego,trace):
        import torch
        with torch.cuda.stream(self.scene_stream),torch.no_grad():
            self.scene_stream.wait_event(trace.root)
            with trace.device('input_transfer'):
                e=ego.pin_memory().cuda(non_blocking=True)
            with trace.device('scoring_ego'):
                e=self.hist_encoding(e)[:,None]
            scene=torch.zeros((1,16,256),device='cuda')
            ready=torch.cuda.Event();ready.record()
        return scene,e,ready

    def reused_scene(self,trace):
        import torch
        from vis_model_v1 import pool_raw
        assert self.raw_visual is not None
        producer=torch.cuda.Event();producer.record()
        with torch.cuda.stream(self.scene_stream),torch.no_grad():
            self.scene_stream.wait_event(producer)
            with trace.device('scoring_visual_adapter'):
                scene=self.scene_adapter(pool_raw(self.raw_visual)[None])
            ready=torch.cuda.Event();ready.record()
        return scene,ready

    def multi_delta(self,mean):
        import numpy as np,torch
        if self.multi.get('static'):return self.fixed_shifts.copy()
        b=self.multi['payload'];B=b['basis'];x=mean.astype(np.float64)@B;D0=b['D0'];values=[np.zeros(384,np.float32)]
        for method in self.multi['methods']:
            for j,e in enumerate(b['experts']):
                if method=='centroid_D0':q=e['centroid_D0'].copy()
                else:
                    saved=e['MLP'];v=torch.from_numpy(((x-saved['mean'])/saved['scale']).astype(np.float32))[None]
                    with torch.no_grad():q=self.multi['models'][j](v)[0].numpy().astype(np.float64)*saved['D0']
                d=(2*q)@B.T;rms=np.linalg.norm(d)/np.sqrt(384.);d*=min(1.,2*D0/max(float(rms),1e-20));values.append((self.cfg['lambda_fixed']*d).astype(np.float32))
        return np.stack(values)[self.multi['slots']]

    def run(self,payload,variant='batch_kv_overlap',keep=False,output_noise=0):
        import torch,numpy as np
        from PIL import Image
        from model.utils.internvl_preprocess import load_image
        from b11_e2e_runtime import Trace,observations,prepare_vlm,noise,chain,apply_fast
        from b8s2_model_v1 import KEYS,proxy
        self.raw_visual=None;initial_vision_calls=self.vision_calls;initial_fallbacks=self.fallbacks;requested_variant=variant;self.fast_enabled=variant.startswith(('fast','affine'));self.affine_enabled=variant.startswith('affine')
        if self.fast_enabled:variant='batch_kv_overlap'
        self.guard=.001 if requested_variant=='affine_guarded' else 0.
        batched=variant!='serial';overlap=variant=='batch_kv_overlap';use_cache=batched
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();trace=Trace();self.active_trace=trace
        with torch.no_grad():
            with trace.host('preprocessing'):
                front=Image.open(io.BytesIO(payload['jpeg'][0])).convert('RGB');features,aux,ego=observations(payload['case']);aux_cpu=aux
            future=self.pool.submit(self.visual_features,payload,front,ego,trace) if overlap and not self.base else None
            with trace.host('preprocessing'):
                pixels=load_image(np.asarray(front),max_num=12);host,flags=prepare_vlm(self.backbone,features,pixels);aux=aux.pin_memory()
            with trace.device('input_transfer'):
                inputs={k:v.cuda(non_blocking=True) for k,v in host.items()};aux=aux.cuda(non_blocking=True)
            with trace.device('recogdrive_vlm'):
                hidden=self.backbone.model(**inputs,image_flags=flags,use_cache=not self.fast_enabled,output_hidden_states=False,return_dict=True).logits.float();z=self.head.feature_encoder(hidden)
            scene_override=self.reused_scene(trace) if self.visual_mode=='REUSE_RCD' else None
            mask=inputs['attention_mask'].bool();draws=noise(payload['case']['token']);choice=torch.zeros((),device='cuda',dtype=torch.long);scores=None;q=None;scene=None;native_ego=None;delta=torch.zeros((1,1,384),device='cuda');edited=z;cache_hits=0
            if not self.base:
                if not overlap:
                    torch.cuda.current_stream().synchronize();future=self.pool.submit(self.visual_features,payload,front,ego,trace);future.result()[2].synchronize()
                image=(inputs['input_ids']==self.backbone.img_context_token_id)&mask;text=mask&~image
                if self.multi is None:
                    counts=[int(image.sum()),int(text.sum())]
                    with trace.device('expert_construction'):roles=torch.stack([z[0,image[0]].double().mean(0),z[0,text[0]].double().mean(0)]).cpu().numpy()
                    with trace.host('expert_construction'):request=self.factory.predict_case(self.program,roles,np.array(counts,np.int64),aux_cpu[0].numpy())
                    with trace.device('expert_construction'):
                        factor=np.float32(self.cfg['lambda_fixed']);requested=torch.tensor(np.concatenate([np.zeros((1,2,384),np.float32),request['requested_shifts_float32']])*factor,device='cuda');caps=torch.tensor(np.r_[0.,request['cap_RMS_float64']]*float(factor),device='cuda',dtype=torch.float64);actual=apply_fast(z,image,text,requested,caps,counts);edited=actual['interfaces'];delta=actual['actual_role_shifts'][:,0][None]
                else:
                    if self.fast_enabled and self.constant_delta is not None:
                        delta=self.constant_delta;edited=None
                    else:
                        with trace.device('expert_construction'):on_host=z[0].cpu().numpy();valid=mask[0].cpu().numpy()
                        with trace.host('expert_construction'):shifts=self.multi_delta(on_host[valid].mean(0))
                        with trace.device('expert_construction'):delta=torch.tensor(shifts,device='cuda')[None];edited=z+mask[0][None,:,None].float()*delta[0,:,None]
                if hasattr(self.proxy_cache,'set_context'):
                    self.proxy_cache.set_context(mask,delta);self.proxy_cache.affine=self.affine_enabled
                with trace.device('candidate_behavior'):
                    queries=[];chunk=self.count if batched else 1
                    for first in range(0,self.count,chunk):
                        if self.proxy_cache is not None:self.proxy_cache.begin(use_cache)
                        out=self.model(dict(z=z,mask=mask,aux=aux,delta=delta[:,first:first+chunk],probe=draws[None]))
                        if self.proxy_cache is not None:cache_hits+=self.proxy_cache.hits;self.proxy_cache.end()
                        queries.append(self.parts['position'](out['trajectory'].flatten(-2)))
                    q=torch.cat(queries,1)
                scene,native_ego,ready=future.result();torch.cuda.current_stream().wait_event(ready)
                if scene_override is not None:
                    scene,ready=scene_override;torch.cuda.current_stream().wait_event(ready)
                with trace.device('joint_scoring'):
                    h=self.parts['attention'](q,scene)+native_ego;logits=torch.stack([self.parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
                    if self.cfg.get('base_family')=='IL_V2':
                        nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1);weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.);scores=10*nc+13*dac+6*ddc+weighted
                    else:scores=proxy(logits)
                    choice=scores[0].argmax()
                    if self.affine_enabled and self.guard and float(scores[0].topk(2).values.diff().abs()[0])<self.guard:
                        self.fallbacks+=1;self.proxy_cache.affine=False;self.proxy_cache.begin(True)
                        fallback=self.model(dict(z=z,mask=mask,aux=aux,delta=delta,probe=draws[None]));self.proxy_cache.end()
                        q=self.parts['position'](fallback['trajectory'].flatten(-2));h=self.parts['attention'](q,scene)+native_ego
                        logits=torch.stack([self.parts['heads'][k](h).squeeze(-1) for k in KEYS],-1)
                        nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
                        scores=10*nc+13*dac+6*ddc+torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.);choice=scores[0].argmax()
            with trace.device('final_action'):
                branch=(z+mask[:,:,None].float()*delta.index_select(1,choice.reshape(1))) if edited is None else edited.index_select(0,choice.reshape(1));selected_draws=draws if output_noise==0 else noise(payload['case']['token'],output_noise);final,hits=chain(self.head,branch,aux,selected_draws,self.head_cache,use_cache);cache_hits+=hits
            with trace.device('output_transfer'):result=final[0].cpu().numpy()
            metrics=trace.finish();self.active_trace=None;assert self.vision_calls-initial_vision_calls==1;metrics.update(index=payload['case']['index'],variant=requested_variant,affine_fallbacks=self.fallbacks,affine_this_fallback=self.fallbacks>initial_fallbacks,parameter_counts=self.parameter_counts,visual_mode=self.visual_mode,original_visual_calls=self.vision_calls-initial_vision_calls,independent_DINO_calls=0,choice=int(choice),storage_read_ms=payload['storage_read_ms'],cross_KV_cache_hits=cache_hits,trajectory=result.tolist(),candidates=1 if self.base else self.count)
            if keep and edited is None:edited=z+mask[0][None,:,None].float()*delta[0,:,None]
            if keep:self.last=dict(z=z.detach().cpu(),mask=mask.detach().cpu(),aux=aux.detach().cpu(),edited=edited.detach().cpu(),delta=delta.detach().cpu(),scene=scene.detach().cpu() if scene is not None else None,ego=native_ego.detach().cpu() if native_ego is not None else None,q=q.detach().cpu() if q is not None else None,scores=scores.detach().cpu() if scores is not None else None)
            self.raw_visual=None
            assert all(p._version==v and p.grad is None for p,v in self.weight_versions)
            return metrics
