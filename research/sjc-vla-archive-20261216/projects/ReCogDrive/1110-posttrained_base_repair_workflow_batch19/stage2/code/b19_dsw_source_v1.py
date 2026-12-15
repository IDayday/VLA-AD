"""DSW actual source actor, regenerated condition, native G replay and repair gradients."""
from b19_common import *
import argparse,fcntl,concurrent.futures,multiprocessing

def main(branch):
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        print('B19_S2_DSW_WAIT_LOCK',branch,flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        setup('stage2/DSW/'+branch)
        import torch,numpy as np
        from b19_source_actor_v1 import load_source
        from b19_model_v1 import Model
        from b19_metric_v1 import initialize,score
        from vlm_core import raw_features
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        source,reader,chosen=load_source(branch);cases=read(branch_root(branch)/'pairs/CASES.json')['pilot_cases'][:2]
        checks=[]
        for case in cases:
            row=dict(case,domain='REAL',identity='REAL|'+case['token']);item=reader.one(row)
            with torch.no_grad():
                hidden,_=source.hidden(item['features']);raw,_=source.hidden(raw_features(row));hidden_error=float((hidden-raw).abs().max())
                assert hidden_error<1e-4,hidden_error
                post=source.head.feature_encoder(hidden)[0]
            folder=branch_root(branch)/'input_cache_post/v1/DSW/cases'/case['token'];folder.mkdir(parents=True,exist_ok=True)
            for k,v in [('z',post.float().cpu().numpy()),('mask',item['mask'].numpy()),('aux',item['aux'].numpy())]:
                assert not (folder/(k+'.npy')).exists();np.save(folder/(k+'.npy'),v)
            save(folder/'COMPLETE.json',dict(status='DSW_OWN_UPDATED_LANGUAGE_POST384',index=case['global_index'],folder=str(folder),
                source=ref(branch_root(branch)/'base/SOURCE_SELECTION_V1.json'),cached_vs_raw_hidden_max=hidden_error))
            native=Model(branch);info=native.prepare(case);plans=[];errors=[]
            reference=read(Path(native.baseline['populations']['TRAIN']['root'])/'generation/cases'/case['token']/'COMPLETE.json')
            expected=np.load(reference['array']['path'])
            with torch.no_grad():
                for n in range(5):
                    direct=source.trajectory(hidden,item['aux'][None].cuda(),case['token'],n)
                    cached=native.predict(None,case['token'],n)
                    err=float((cached-direct).abs().max());old=float(np.max(abs(cached.cpu().numpy()-expected[n])))
                    assert err<2e-4 and old<2e-4,(err,old)
                    plans.append(cached.cpu().numpy());errors.append(dict(noise=n,source_vs_post_error=err,prior_plan_error=old))
            delta=torch.nn.Parameter(torch.zeros(384,device='cuda'));edited,_=native.edit(delta,.02)
            assert torch.equal(edited.detach(),native.z)
            prediction=native.predict(edited,case['token']);loss=torch.nn.functional.smooth_l1_loss(prediction[:,:2]/prediction.new_tensor([40.,10.]),native.target[:,:2]/prediction.new_tensor([40.,10.]))
            loss.backward();assert torch.isfinite(delta.grad).all() and float(delta.grad.norm())>0
            native.verify();grad=float(delta.grad.norm())
            with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(branch,)) as pool:
                feedback=pool.submit(score,dict(case=case,records=[dict(arm='Base',noise=n,trajectory=p) for n,p in enumerate(plans)])).result(timeout=600)
            assert abs(feedback[0]['conditional_ePDMS']-case['baseline_ePDMS_S0'])<1e-8
            assert max(abs(x['population_marginal_scaled']) for x in feedback)<1e-8
            checks.append(dict(index=case['global_index'],cached_raw_hidden_error=hidden_error,errors=errors,delta_gradient=grad))
            del native,hidden,raw,post,delta,edited,prediction,loss;torch.cuda.empty_cache()
        save(branch_root(branch)/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json',dict(status='PASS_B19_UPDATED_BASE_DSW_CHAIN_GRADIENT_OWN_NEIGHBOR_V2',
            branch=branch,source=chosen,comparisons=checks,original_parameters_frozen=True,zero_edit_exact=True,
            updated_language_recomputed=True,old_final_language_tokens_not_reused=True,actual_single_DSW_GPU=True,not_a_real16_gate=True,
            peak_GiB=torch.cuda.max_memory_allocated()/2**30,time=stamp()))
        print('B19_S2_DSW_SOURCE_AND_REPAIR_PASS',branch,chosen['experiment'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
