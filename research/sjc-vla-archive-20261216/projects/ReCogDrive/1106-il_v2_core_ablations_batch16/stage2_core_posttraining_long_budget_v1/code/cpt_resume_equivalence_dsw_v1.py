"""Actual next native update replay from full checkpoint; exact actor/loss equality."""
from cpt_common_v1 import *
import argparse, concurrent.futures, multiprocessing, random


def run(exp):
    setup('dsw_resume_'+exp)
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
    results=[]
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as pool:
        model=Model(cfg,pool)
        opt=torch.optim.AdamW(model.optimizer_groups(),betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        scaler=torch.cuda.amp.GradScaler(init_scale=128.)
        for trial in range(2):
            # Reload a fresh mmap: scalar optimizer steps must not alias a previous trial.
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
            model.restore_actor(saved['actor'])
            opt.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            torch.set_rng_state(saved['torch_rng'])
            torch.cuda.set_rng_state(saved['cuda_rng'])
            np.random.set_state(saved['numpy_rng'])
            random.setstate(saved['python_rng'])
            model.train()
            opt.zero_grad(set_to_none=True)
            loss=model(item)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gradient=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True))
            before=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            assert scaler.get_scale()>=before
            model.verify(full_reference=True)
            digest=hashlib.sha256()
            for n,p in model.named_parameters():
                if p.requires_grad:
                    digest.update(n.encode())
                    digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            results.append(dict(loss=float(loss.detach()),gradient=gradient,actor_digest=digest.hexdigest(),details=model.details.copy()))
            del saved,loss
        assert results[0]==results[1],results
    save(ROOT/'acceptance'/(exp+'_DSW_NEXT_UPDATE_REPLAY_V1.json'),dict(status='PASS_CPT_EXACT_NATIVE_NEXT_UPDATE_AFTER_FULL_STATE_RESTORE',
         experiment=exp,source=ref(checkpoint),trials=results,world=1,engineering_only=True,
         full_actor_hash_equal=True,loss_gradient_and_reward_equal=True,optimizer_scaler_and_all_RNG_restored=True,
         seconds=time.monotonic()-begin,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print('CPT_NEXT_UPDATE_RESTORE_EXACT_PASS',exp,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',required=True)
    run(p.parse_args().experiment)
