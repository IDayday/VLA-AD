"""Single DSW real input, E0, gradient, teacher and checkpoint-resume gate."""
from vp_common_v2 import *
import argparse,fcntl,concurrent.futures,multiprocessing
def main(a):
    lock=B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    with lock.open('a+') as f:
        print('WAITING_DSW_SINGLE_GPU_LOCK',flush=True);fcntl.flock(f,fcntl.LOCK_EX)
        setup('DSW/'+a.experiment)
        import torch,numpy as np
        from vp_model_v3 import Model,Reader,load_cached_projector
        from vp_reward_v2 import reward_init
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.device_count()==1
        cfg=read(ROOT/'configs'/f'{a.experiment}.json')
        if cfg['kind']=='HT':cfg=dict(cfg,lambda_T=read(ROOT/'acceptance/HT_CALIBRATION_V1.json')['lambda_T'],lambda_HT_requires_calibration=False)
        data=read(ROOT/'manifests/DATA.json');reader=Reader()
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=reward_init) as pool:
            model=Model(cfg,pool);model.eval();item=reader.one(data['real'][0]);start=time.monotonic()
            with torch.no_grad():
                hidden,inputs=model.hidden(item['features']);err=float((hidden[0]-item['base'].cuda()).abs().max())
                assert err<1e-4,('E0 VLM',err)
                pred=model.trajectory(hidden,item['aux'][None].cuda(),item['row']['token'])
                expected=reader.plans[item['row']['global_index'],0,0]
                e0=float(np.max(abs(pred.cpu().numpy()-expected)));assert e0<2e-4,('E0 trajectory',e0)
                from b10_driver_teacher import sample_chain
                z=load_cached_projector(item['base'][None].cuda())+item['mask'][None,:,None].cuda()*item['teacher_delta'][None,None].cuda()
                teacher=sample_chain(model.head,z,item['aux'][None].cuda(),item['row']['token'])[1]
                terror=float(np.max(abs(teacher.cpu().numpy()-item['teacher_plans'][0].numpy())))
                assert terror<2e-4,('Teacher reconstruction',terror,item['teacher_k'])
            print('E0_AND_TEACHER_PASS',err,e0,terror,flush=True)
            opt=torch.optim.AdamW(model.optimizer_groups(),betas=(.9,.95),weight_decay=1e-4)
            scale=torch.cuda.amp.GradScaler(init_scale=128.)
            records=[]
            for n,j in enumerate([0,data['hard_offsets'][0]]):
                item=reader.one(data['real'][j]);opt.zero_grad(set_to_none=True);model.train()
                loss=model(item,n);scale.scale(loss).backward();scale.unscale_(opt)
                params=[p for p in model.parameters() if p.requires_grad]
                grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                lmgrad=sum(float(p.grad.float().square().sum()) for k,p in model.named_parameters() if k.startswith('backbone.') and p.requires_grad and p.grad is not None)**.5
                assert grad>0 and lmgrad>0,(grad,lmgrad)
                old=scale.get_scale();scale.step(opt);scale.update();assert scale.get_scale()>=old
                model.verify();records.append(dict(loss=float(loss.detach()),gradient=grad,language_gradient=lmgrad,details=model.details,token=item['row']['token']))
                print('ACTUAL_UPDATE_PASS',n,records[-1],flush=True)
            out=ROOT/'engineering'/a.experiment/a.scope;out.mkdir(parents=True,exist_ok=True)
            path=out/'resume.pt';assert not path.exists()
            actor=model.actor_state();torch.save(dict(actor=actor,optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),path)
            saved=torch.load(path,map_location='cpu',weights_only=False)
            assert all(torch.equal(v,saved['actor'][k]) for k,v in actor.items())
            model.restore_actor(saved['actor']);model.verify()
            save(out/'COMPLETE.json',dict(status='PASS_VLM_DSW_ENGINEERING',experiment=a.experiment,E0_hidden_error=err,E0_trajectory_error=e0,teacher_replay_error=terror,
                 updates=records,checkpoint=ref(path),manifest=model.manifest,peak_GiB=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-start,engineering_only=True))
            print('VLM_DSW_PASS',a.experiment,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',default='S226');p.add_argument('--scope',default='dsw_v1');main(p.parse_args())
