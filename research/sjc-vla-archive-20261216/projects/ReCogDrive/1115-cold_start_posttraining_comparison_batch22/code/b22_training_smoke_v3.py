"""DSW only: real head updates, freeze audit, resume, RL signal and exact EC."""
from b22_common_v1 import *
import concurrent.futures,contextlib,copy,fcntl,lzma,multiprocessing,pickle,random,resource

def prepare():
    import numpy as np
    from b22_original_v3 import OriginalData,Extractor
    meta=OriginalData();graph=read(ROOT/'manifests/NEIGHBORS_V1.json')['neighbors']
    ids=meta.meta['indices']['TRAIN'][:2];needed=set(ids)
    for i in ids:
        needed.update(v for k,v in graph[i].items() if k in ['previous','following'] and v is not None)
    model=Extractor();artifacts={}
    for i in sorted(needed):
        row,case,gt=meta.one(i,GT=True);out,_,cost=model.one(case,base=False)
        path=ROOT/'engineering/training_inputs_v1'/row['token']/'FRESH.npz'
        artifacts[str(i)]=npz(path,**out,GT=gt)
    save(ROOT/'engineering/training_inputs_v1/COMPLETE.json',dict(status='B22_OWN_RAW_TRAINING_SMOKE_INPUTS',time=stamp(),
         current_indices=ids,artifacts=artifacts,neighbors_source=ref(ROOT/'manifests/NEIGHBORS_V1.json'),no_historical_derived_inputs=True))
    del model

def norm(values):
    import torch
    return float(torch.sqrt(sum(v.detach().float().square().sum() for v in values if v is not None)))

def main():
    setup('training_DSW')
    lock=(B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    import torch,numpy as np
    from b22_model_v1 import Model,Reader,digest
    from b22_v2_cpu_v1 import initialize
    from b22_counter_v2 import CounterMode
    torch.set_num_threads(1);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    inputs=ROOT/'engineering/training_inputs_v1/COMPLETE.json'
    if not inputs.exists():prepare();torch.cuda.empty_cache()
    dummy=ROOT/'manifests/NATIVE_REWARD_DISPATCH_V1.pkl.xz'
    if not dummy.exists():
        with lzma.open(dummy,'xb') as f:pickle.dump(dict(task='B22_new_current_context_reward_dispatch_only'),f)
    records=[];begin=time.monotonic();cpu=time.process_time()
    for kind in ['SFT','GRPO']:
        torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
        reader=Reader('B22-'+kind+'-NAT',engineering=inputs);ids=read(inputs)['current_indices'][1:2]
        ctx=concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) if kind=='GRPO' else contextlib.nullcontext(None)
        with ctx as pool:
            cfg=dict(kind=kind,engineering=True);model=Model(cfg,reader,pool);params=[p for p in model.parameters() if p.requires_grad]
            assert not any(p.requires_grad for n,p in model.named_parameters() if n.startswith(('head.feature_encoder.','head.eta.','head.old_policy.')))
            opt=torch.optim.AdamW(params,lr=1e-5,betas=(.9,.999),weight_decay=.01);steps=[]
            item=reader.batch(ids,GT=kind=='SFT')
            for update in range(2):
                opt.zero_grad(set_to_none=True);model.prepare_context(ids,update,'DSW_'+kind)
                with torch._dynamo.config.patch(disable=True),CounterMode() as counter:
                    loss=model(item)
                    if kind=='GRPO' and update==0:
                        pg=torch.autograd.grad(model.last_losses['policy'],params,retain_graph=True,allow_unused=True)
                        bg=torch.autograd.grad(model.last_losses['reference_BC'],params,retain_graph=True,allow_unused=True)
                        independent=dict(policy_parameter_gradient_norm=norm(pg),reference_parameter_gradient_norm=norm(bg),extra_probe_backward_excluded_from_production=True)
                        del pg,bg
                    loss.backward()
                    gradient=float(torch.nn.utils.clip_grad_norm_(params,1.));assert np.isfinite(gradient)
                    before=params[0].detach().clone();opt.step()
                model.verify(full=True);assert torch.isfinite(loss)
                row=dict(update=update+1,loss=float(loss.detach()),gradient=gradient,
                    first_parameter_max_change=float((params[0].detach()-before).abs().max()),details=copy.deepcopy(model.details),FLOPs=counter.result())
                if kind=='GRPO' and update==0:row['independent_gradient_probe']=independent
                if kind=='GRPO' and update==0:
                    from b22_v2_cpu_v1 import verify_local_replacement
                    row['official_EC_alignment']=pool.submit(verify_local_replacement,model.last_reward_jobs[0]).result(timeout=1800)
                    row['counter_contains_extra_probe_backwards']=True
                steps.append(row)
                if update==0:
                    saved=dict(actor=copy.deepcopy(model.actor_state()),optimizer=copy.deepcopy(opt.state_dict()),
                        RNG=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate()))
                else:expected_actor=model.actor_state();expected_loss=float(loss.detach())
            # Replay the second update from full optimizer/RNG state; no hidden resume reset.
            model.restore(saved['actor']);opt.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['RNG']['torch']);torch.cuda.set_rng_state(saved['RNG']['cuda'])
            np.random.set_state(saved['RNG']['numpy']);random.setstate(saved['RNG']['python'])
            opt.zero_grad(set_to_none=True);model.prepare_context(ids,1,'DSW_'+kind)
            with torch._dynamo.config.patch(disable=True):
                replay=model(item);replay.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
            difference=max(float((v-expected_actor[n]).abs().max()) for n,v in model.actor_state().items())
            assert difference<1e-6,(kind,difference)
            model.verify(full=True)
            records.append(dict(kind=kind,manifest=model.manifest,steps=steps,resume_actor_max_error=difference,
                resume_loss_error=abs(float(replay.detach())-expected_loss),peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                frozen_interface_and_reference_verified=True))
            print('B22_NATIVE_HEAD_DSW_UPDATE_PASS',kind,'parameters',model.manifest['trainable_parameters'],'resume',difference,flush=True)
            del model,opt,params,item;torch.cuda.empty_cache()
    save(ROOT/'acceptance/NATIVE_TRAINING_DSW_V3.json',dict(status='PASS_B22_NATIVE_SFT_GRPO_DSW_UPDATES_AND_RESUME',time=stamp(),
        rows=records,actual_GPUs=1,does_not_replace_actual16_gate=True,wall_seconds=time.monotonic()-begin,CPU_seconds=time.process_time()-cpu))

if __name__=='__main__':main()
