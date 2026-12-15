"""Actual single-DSW E0, native gradients, v2 reward and exact resume checks."""
from native_common_v1 import *
import fcntl,concurrent.futures,multiprocessing,argparse

def main(kind):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('DSW/'+kind)
        import torch,numpy as np,random
        from native_model_v3 import Objective,Reader,reward_init,digest
        from transformers.feature_extraction_utils import BatchFeature
        from b13_common import seed
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.device_count()==1;torch.manual_seed(SEED)
        data=read(ROOT/'manifests/DATA_V1.json');reader=Reader();normal=next(r for r in data['real'] if r['global_index'] not in {data['real'][j]['global_index'] for j in data['hard_offsets']})
        sample=[normal,data['real'][data['hard_offsets'][0]],data['synthetic'][0]];checks=[]
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as pool:
            model=Objective.create(kind,pool);model.eval();h,aux,gt=reader.batch(sample);h=h.cuda();aux=aux.cuda();gt=gt.cuda()
            torch.manual_seed(seed(normal['token'],0));torch.cuda.manual_seed_all(seed(normal['token'],0))
            with torch.no_grad():plan=model.head.get_action(h[:1],BatchFeature(data=dict(his_traj=aux[:1,:12],status_feature=aux[:1,12:20])),deterministic=False)['pred_traj']
            old=read(IL/'scores/TRAIN'/normal['token']/'COMPLETE.json');original=read(old['trajectory_sources'][0]['path']) if len(old['trajectory_sources'])==5 else None
            if original is None:
                d=read(IL/'predictions/TRAIN'/normal['token']/'COMPLETE.json');expected=np.load(d['artifact']['path'])['trajectories'][0]
            else:expected=np.asarray(original['trajectory'],np.float32)
            e0=float(np.max(abs(plan[0].cpu().numpy()-expected)));assert e0<2e-4,e0
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4,betas=(.9,.95));scaler=torch.cuda.amp.GradScaler(init_scale=1024.);model.train()
            before=model.head.feature_encoder.weight.detach().clone()
            for index in [0,1,2]:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss=model(h[index:index+1],aux[index:index+1],gt[index:index+1],[sample[index]])
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer)
                grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True));projector_grad=float(model.head.feature_encoder.weight.grad.norm())
                assert grad>0 and projector_grad>0;scaler.step(optimizer);scaler.update();model.verify()
                checks.append(dict(domain=sample[index]['domain'],identity=sample[index]['identity'],loss=float(loss),gradient=grad,projector_gradient=projector_grad,details=model.details))
            change=float((model.head.feature_encoder.weight-before).abs().max());assert change>0
            folder=ROOT/'engineering/DSW_v4'/kind;folder.mkdir(parents=True,exist_ok=True);target=folder/'resume.pt';assert not target.exists()
            torch.save(dict(state=model.actor_state(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),completed_updates=3),target)
            restore=torch.load(target,map_location='cpu',weights_only=False)
            for k,v in restore['state'].items():assert torch.equal(v,model.actor_state()[k])
            copy_model=Objective.create(kind,pool);copy_model.head.load_state_dict(restore['state'],strict=False)
            for k,v in copy_model.actor_state().items():assert torch.equal(v,restore['state'][k])
            save(ROOT/f'acceptance/DSW_{kind}_LOW_SCALE_V1.json',dict(status='PASS_NATIVE_'+kind+'_DSW',E0_original_IL_error=e0,real_normal_failure_and_synthetic_checks=checks,
                projector_max_update=change,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),reference_unchanged=kind=='GRPO',
                actual_optimizer_updates=3,resume_state_equal=True,checkpoint=ref(target),peak_GiB=torch.cuda.max_memory_allocated()/2**30,engineering_only=True))
            print('NATIVE_DSW_ACTUAL_UPDATE_AND_RESUME_PASS',kind,e0,change,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['SFT','GRPO']);main(p.parse_args().kind)
