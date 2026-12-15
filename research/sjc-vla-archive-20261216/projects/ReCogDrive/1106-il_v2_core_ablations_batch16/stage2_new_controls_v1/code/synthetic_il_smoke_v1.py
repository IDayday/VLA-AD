"""Two raw synthetic domains through current IL, all fixed experts and frozen A3."""
from s215_common_v1 import *
import fcntl

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        from synthetic_il_inputs_v1 import CurrentILRawEncoder
        encoder=CurrentILRawEncoder();identity=encoder.verify_released_head()
        import torch,numpy as np
        from b10_driver_teacher import sample_chain,random_stream
        from b13_il_core import make_model
        base=read(B16/'resources/NEW_BASELINE.json');cfg=read(base['config']['path'])
        assert ref(base['auxiliary']['path'])==base['auxiliary']
        auxiliary=make_model(cfg).cuda().eval().requires_grad_(False)
        saved=torch.load(base['auxiliary']['path'],map_location='cpu',weights_only=False)
        auxiliary.bridge.load_state_dict(saved['bridge'],strict=True);auxiliary.set_calls(3)
        fb=read(base['feedback']['path']);bank=np.load(fb['arrays']['delta'],mmap_mode='r')[0].copy()
        assert bank.shape==(33,384) and not bank[0].any()
        e0=read(ROOT/'S216_targeted_build/audit/DSW/COMPLETE.json')['records']
        enterprise=next(r for r in e0 if r['legal_TRAIN_ancestry'] and r['plausible_full_v2_support'])
        sim=read(ROOT/'S217_score_aux/audit/DSW/COMPLETE.json')['records'][0]
        reviews=[]
        for kind,row in [('enterprise',enterprise),('SimScale',sim)]:
            pack,proof=encoder.encode(row,strict=True);token=pack['token']
            z=torch.from_numpy(pack['z']).cuda()[None];mask=torch.from_numpy(pack['mask']).cuda()
            aux=torch.from_numpy(pack['aux']).cuda()[None];plans=[]
            with torch.no_grad():
                for k in range(33):
                    edited=z+mask[None,:,None].float()*torch.from_numpy(bank[k]).cuda()[None,None]
                    values=[sample_chain(encoder.head,edited,aux,token,noise=n)[1].cpu().numpy() for n in range(5)]
                    plans.append(values)
                initial,increments=random_stream(token,noise=0);probe=torch.stack([initial[0]]+[v[0] for v in increments])
                e=dict(z=z,mask=mask[None],aux=aux,delta=torch.from_numpy(bank).cuda()[None],probe=probe[None])
                predicted=auxiliary(e)['trajectory'][0].cpu().numpy()
            plans=np.asarray(plans,np.float32);assert plans.shape==(33,5,8,3) and np.isfinite(plans).all()
            assert abs(plans[0,0]-pack['Base_S0']).max()<2e-4 and predicted.shape==(33,8,3) and np.isfinite(predicted).all()
            folder=ROOT/'synthetic_il_engineering_v1'/kind;folder.mkdir(parents=True,exist_ok=False)
            path=folder/'NEUTRAL_INPUTS_AND_PLANS.npz';np.savez(path,**{k:v for k,v in pack.items() if k!='token'},
                G5_actual=plans,A3_prediction_S0=predicted,probe_S0=probe.cpu().numpy(),delta=bank)
            record=dict(status='PASS_CURRENT_IL_SYNTHETIC_RAW_G5_AND_MAIN_A3_DSW',domain=kind,token=token,
                arrays=ref(path),proof=proof,IL_head_identity=identity,main_A3=base['auxiliary'],
                main_library_feedback=base['feedback'],all33_candidates_and_five_noises=True,
                no_old_RL_hidden_or_labels_used=True,engineering_only=True,not_an_optimized_GT_pair_or_full_population_score=True)
            save(folder/'COMPLETE.json',record);reviews.append(ref(folder/'COMPLETE.json'))
            print('CURRENT_IL_RAW_G5_A3_SYNTHETIC_DSW_PASS',kind,token,flush=True)
        save(ROOT/'resources/SYNTHETIC_CURRENT_IL_DSW_ACCEPTANCE_V1.json',dict(status='PASS_BOTH_SYNTHETIC_DOMAINS_CURRENT_IL_RAW_MODEL_DSW',
            rows=reviews,no_TUNE_or_TEST_sources=True,actual_native_get_action_matched=True))

if __name__=='__main__':main()
