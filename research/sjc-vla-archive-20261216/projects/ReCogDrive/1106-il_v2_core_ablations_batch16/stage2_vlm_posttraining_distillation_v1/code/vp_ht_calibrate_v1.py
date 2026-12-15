"""TRAIN-only matched H/T gradient calibration and weighted HT real updates."""
from vp_common import *
import fcntl
def main():
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);setup('HT_calibration')
        import torch,numpy as np
        from torch.nn import functional as F
        from vp_model_v2 import Model,Reader,load_cached_projector
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        data=read(ROOT/'manifests/DATA.json');reader=Reader();cfg=read(ROOT/'configs/S238.json');model=Model(cfg)
        rng=np.random.default_rng(SEED);indices=list(rng.choice(len(data['real']),16,replace=False))+list(rng.choice(data['hard_offsets'],16,replace=False))
        params=[p for p in model.parameters() if p.requires_grad];records=[]
        for number,i in enumerate(indices):
            item=reader.one(data['real'][int(i)]);h,_=model.hidden(item['features']);z=model.head.feature_encoder(h)
            with torch.no_grad():teacher=load_cached_projector(item['base'][None].cuda())+item['mask'][None,:,None].cuda()*item['teacher_delta'][None,None].cuda()
            lh=F.mse_loss(z,teacher);pred=model.trajectory(h,item['aux'][None].cuda(),item['row']['token'],0);target=item['teacher_plans'][0].cuda()
            lt=F.smooth_l1_loss(pred[:,:2]/pred.new_tensor([40.,10.]),target[:,:2]/pred.new_tensor([40.,10.]))+.1*(1-torch.cos(pred[:,2]-target[:,2])).mean()
            gh=torch.autograd.grad(lh,params,retain_graph=True,allow_unused=True);nh=sum(float(g.detach().square().sum()) for g in gh if g is not None)**.5;del gh
            gt=torch.autograd.grad(lt,params,allow_unused=True);nt=sum(float(g.detach().square().sum()) for g in gt if g is not None)**.5;del gt
            records.append(dict(index=int(i),token=item['row']['token'],teacher_k=item['teacher_k'],H=float(lh.detach()),T=float(lt.detach()),H_gradient=nh,T_gradient=nt,ratio=nh/nt if nt>1e-12 else None))
            print('HT_TRAIN_CALIBRATION',number,records[-1],flush=True);del item,h,z,teacher,pred,lh,lt
        ratios=[x['ratio'] for x in records if x['ratio'] is not None and x['H_gradient']>1e-10 and x['teacher_k']!=0]
        assert len(ratios)>=8;weight=float(np.median(ratios));assert np.isfinite(weight) and weight>0
        model.cfg=dict(cfg,lambda_T=weight,lambda_HT_requires_calibration=False)
        opt=torch.optim.AdamW(model.optimizer_groups(),betas=(.9,.95),weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=128.);updates=[]
        for j in [0,data['hard_offsets'][0]]:
            opt.zero_grad(set_to_none=True);item=reader.one(data['real'][j]);loss=model(item,0);scaler.scale(loss).backward();scaler.unscale_(opt)
            grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));assert grad>0
            old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=old;model.verify();updates.append(dict(loss=float(loss.detach()),gradient=grad))
        save(ROOT/'acceptance/HT_CALIBRATION_V1.json',dict(status='PASS_TRAIN_ONLY_HT_GRADIENT_CALIBRATION',lambda_H=1.,lambda_T=weight,method='median nonzero per-scene full trainable gradient norm ratio; same calibration for NAT/H50',records=records,weighted_actual_updates=updates,TRAIN_only=True,TUNE_TEST_not_read=True,all_from_original_IL=True))
        print('HT_CALIBRATION_PASS',weight,flush=True)
if __name__=='__main__':main()
