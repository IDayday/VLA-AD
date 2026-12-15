"""Same native objectives; validate the two permitted conservative samplers."""
from native_common_v1 import *
import fcntl,concurrent.futures,multiprocessing
if __name__=='__main__':
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('calibration_DSW');import torch,numpy as np
        from native_model_v3 import Objective,Reader,reward_init
        from native_train_v5 import batches
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;data=read(ROOT/'manifests/DATA_V1.json');reader=Reader();checks=[]
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as pool:
            for alias in ['S221_S10','S222_H25']:
                c=read(ROOT/f'manifests/{alias}_COURSE_V1.json');ordered=batches(c,data,0,c['segment_steps']);domains=[r['domain'] for batch in ordered for r in batch]
                actual=domains.count('SYNTHETIC')/len(domains);expected=c['synthetic_ratio'];assert abs(actual-expected)<=1/len(domains)
                if c['kind']=='SFT':rows=[next(r for batch in ordered for r in batch if r['domain']=='SYNTHETIC')]
                else:rows=[data['real'][data['hard_offsets'][0]]]
                torch.manual_seed(SEED);model=Objective.create(c['kind'],pool);model.train();h,aux,gt=reader.batch(rows);optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,betas=(.9,.95),weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=1024.)
                with torch.autocast('cuda',dtype=torch.float16):loss=model(h.cuda(),aux.cuda(),gt.cuda(),rows)
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);g=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True));assert g>0
                scaler.step(optimizer);scaler.update();model.verify();checks.append(dict(variant=alias,actual_synthetic_exposure=actual,loss=float(loss.detach()),gradient=g,reference_unchanged=c['kind']=='GRPO'))
                del model,optimizer;torch.cuda.empty_cache()
        save(ROOT/'acceptance/BOUNDED_CALIBRATIONS_DSW_V1.json',dict(status='PASS_TWO_CONSERVATIVE_NATIVE_DATA_RECIPES_DSW',rows=checks,same_native_objective=True,actual16_prototype_already_verified=True,no_TEST_used=True))
        print('TWO_BOUNDED_NATIVE_DATA_RECIPE_DSW_PASS',checks,flush=True)
