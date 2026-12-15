"""Separate native mixed-precision repeat variation from checkpoint restore error."""
from cpt_common_v1 import *
import argparse, concurrent.futures, multiprocessing, random, math


def run(exp):
    setup('dsw_resume_numeric_'+exp)
    import torch
    import numpy as np
    from cpt_model_v1 import Model,Reader
    from cpt_reward_v1 import reward_init
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cfg=read(ROOT/'configs'/(exp+'.json'))
    data=read(ROOT/'manifests/DATA_V1.json')
    item=Reader().one(data['real'][data['hard_offsets'][1]],language=cfg['kind']=='SFT')
    checkpoint=ROOT/'engineering/dsw'/exp/'v1/recovery.pt'
    begin=time.monotonic()
    initial_source=ref(checkpoint)
    results=[]
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as pool:
        model=Model(cfg,pool)
        opt=torch.optim.AdamW(model.optimizer_groups(),betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        def reset_rng(state):
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'])
            np.random.set_state(state['numpy_rng'])
            random.setstate(state['python_rng'])
        def gradients(state):
            reset_rng(state)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss=model(item)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True))
            grad={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            rng_hash=hashlib.sha256(torch.get_rng_state().numpy().tobytes()+torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
            return dict(loss=float(loss.detach()),gradient_norm=norm,RNG_after=rng_hash,details=model.details.copy()),grad
        for trial in range(2):
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
            model.restore_actor(saved['actor'])
            opt.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            record,grad=gradients(saved)
            if trial==0:
                reference_grad=grad
                # Repeat backward with unchanged parameters; optimizer has NOT stepped.
                scaler=torch.cuda.amp.GradScaler(init_scale=128.)
                scaler.load_state_dict(saved['scaler'])
                baseline_record,baseline_grad=gradients(saved)
                assert record['loss']==baseline_record['loss'] and record['RNG_after']==baseline_record['RNG_after']
                delta=sum(float((baseline_grad[n].double()-v.double()).square().sum()) for n,v in reference_grad.items())
                denom=sum(float(v.double().square().sum()) for v in reference_grad.values())
                ordinary_relative=math.sqrt(delta/max(denom,1e-30))
                del baseline_grad
            else:
                delta=sum(float((grad[n].double()-v.double()).square().sum()) for n,v in reference_grad.items())
                denom=sum(float(v.double().square().sum()) for v in reference_grad.values())
                restored_relative=math.sqrt(delta/max(denom,1e-30))
            # Trial0 uses its repeated native gradient, same-state variation quantified above.
            before=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            assert scaler.get_scale()>=before
            model.verify(full_reference=True)
            actor=model.actor_state()
            if trial==0:
                first_actor=actor
            else:
                maximum=max(float((actor[n]-v).abs().max()) for n,v in first_actor.items())
                difference=sum(float((actor[n].double()-v.double()).square().sum()) for n,v in first_actor.items())
                magnitude=sum(float(v.double().square().sum()) for v in first_actor.values())
                actor_relative=math.sqrt(difference/max(magnitude,1e-30))
                assert maximum<=2*max(cfg['head_lr'],cfg['language_lr']) and actor_relative<=1e-5,(maximum,actor_relative)
            results.append(record)
            del saved,grad
        assert results[0]['loss']==results[1]['loss'] and results[0]['RNG_after']==results[1]['RNG_after']
        assert restored_relative<=max(2*ordinary_relative,1e-3),(ordinary_relative,restored_relative)
        assert ref(checkpoint)==initial_source
    save(ROOT/'acceptance'/(exp+'_DSW_NEXT_UPDATE_REPLAY_NUMERICAL_V3.json'),dict(status='PASS_CPT_NATIVE_RESTORE_WITH_MEASURED_MIXED_PRECISION_REPEAT_VARIATION',
         experiment=exp,source=initial_source,trials=results,world=1,engineering_only=True,
         bitwise_actor_equality_not_claimed=True,loss_equal=True,RNG_equal=True,
         ordinary_same_state_gradient_repeat_relative=ordinary_relative,restored_gradient_relative=restored_relative,
         actor_max_abs_difference=maximum,actor_relative_L2_difference=actor_relative,
         maximum_absolute_comparison_bound=2*max(cfg['head_lr'],cfg['language_lr']),bound_reason='two peak parameter-update scales; same-state native backward variation measured separately; no bitwise training repeatability claimed',
         optimizer_scaler_and_all_RNG_restored=True,full_checkpoint_bytes_unchanged=True,
         seconds=time.monotonic()-begin,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print('CPT_NEXT_UPDATE_NUMERIC_RESTORE_PASS',exp,ordinary_relative,restored_relative,maximum,actor_relative,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',required=True)
    run(p.parse_args().experiment)
