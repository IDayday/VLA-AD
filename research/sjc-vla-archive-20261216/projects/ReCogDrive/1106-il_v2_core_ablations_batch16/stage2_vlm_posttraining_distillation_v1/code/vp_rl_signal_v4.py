"""TRAIN-only native policy/BC gradient and log-probability-clamp diagnosis."""
from vp_common_v2 import *
import argparse,types,fcntl,concurrent.futures,multiprocessing
def main(a):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup(f'RL_signal/{a.experiment}/{a.scope}')
        import torch,numpy as np
        from vp_model_v3 import Model,Reader
        from vp_reward_v2 import reward_init
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        cfg=read(ROOT/'configs'/f'{a.experiment}.json');assert cfg['kind']=='GRPO'
        panel=read(ROOT/'manifests/DIAGNOSTIC_PANELS_V1.json')['panels']['TRAIN'];indices=panel['natural_512'][:4]+panel['extra_hard_S0_lt70'][:4]
        manifest={int(r['global_index']):r for r in read(ROOT/'manifests/DATA.json')['real']};records=[]
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as rewards:
            model=Model(cfg,rewards)
            if a.source:
                d=read(a.source);saved=torch.load(d.get('weights',d.get('checkpoint'))['path'],map_location='cpu',weights_only=False,mmap=True);model.restore_actor(saved['actor'])
            reader=Reader();captured={};original_grpo=model.head.forward_grpo;original_logp=model.head.get_logprobs;clamps=[]
            def logp(_self,*args,**kwargs):
                value=original_logp(*args,**kwargs);v=value.detach().float()
                clamps.append(dict(shape=list(v.shape),minimum=float(v.min()),maximum=float(v.max()),fraction_at_or_below_minus5=float((v<=-5).float().mean()),fraction_at_or_above2=float((v>=2).float().mean())))
                return value
            def grpo(_self,*args,**kwargs):
                value=original_grpo(*args,**kwargs);captured.update(policy=value['policy_loss'],BC=value['bc_loss']);return value
            model.head.get_logprobs=types.MethodType(logp,model.head);model.head.forward_grpo=types.MethodType(grpo,model.head)
            named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
            def norms(value):
                grads=torch.autograd.grad(value*128.,params,retain_graph=True,allow_unused=True);out={}
                for label,prefix in [('language','backbone.'),('projector','head.feature_encoder.'),('other_head','head.')]:
                    parts=[g.detach().float().square().sum() for (n,_),g in zip(named,grads) if g is not None and n.startswith(prefix) and (label!='other_head' or not n.startswith('head.feature_encoder.'))]
                    out[label]=float(torch.stack(parts).sum().sqrt())/128. if parts else 0.
                return out
            for j,i in enumerate(indices):
                row=dict(manifest[i]);assert 'v2_case' in row;item=reader.one(row);clamps.clear();captured.clear()
                torch.manual_seed(SEED+1009*j);model.zero_grad(set_to_none=True);loss=model(item,0)
                assert torch.isfinite(loss) and len(clamps)==2
                row=dict(index=i,token=row['token'],panel='natural' if j<4 else 'extra_hard',details=dict(model.details),
                         policy_gradients=norms(captured['policy']),reference_BC_gradients=norms(.1*captured['BC']),logprob_clamps=list(clamps))
                assert all(np.isfinite(v) for name in ['policy_gradients','reference_BC_gradients'] for v in row[name].values())
                records.append(row);model.verify();del item,loss;captured.clear()
        save(ROOT/'analysis'/f'{a.experiment}_RL_SIGNAL_{a.scope}.json',dict(status='PASS_NATIVE_RL_SIGNAL_INSTRUMENTATION',experiment=a.experiment,
            source=ref(a.source) if a.source else 'unchanged original IL initialization',records=records,no_parameter_updates=True,gradient_probe_scaling=128.,gradient_norms_reported_after_unscaling=True,
            native_loss_and_clamp_unchanged=True,no_TUNE_or_TEST_used=True,eight_cases_not_a_population_estimate=True,time=stamp()))
        print('NATIVE_RL_SIGNAL_DIAGNOSIS_COMPLETE',a.experiment,'nonzero_policy_language_gradients',sum(r['policy_gradients']['language']>0 for r in records),'of',len(records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',choices=['S228','S229','S232','S233'],required=True);p.add_argument('--scope',default='E0_v3_scaled');p.add_argument('--source',default='');main(p.parse_args())
