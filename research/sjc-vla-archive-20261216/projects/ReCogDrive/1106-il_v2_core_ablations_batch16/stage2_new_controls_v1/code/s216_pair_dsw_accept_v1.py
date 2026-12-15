"""Independent DSW replay/cap/gradient and warm-start test before actual16 submission."""
from s216_pair_worker_v1 import *

def main():
    import numpy as np,torch
    from s216_pair_model_v1 import Model
    from s216_pair_metric_v1 import initialize
    case=read(PAIR/'DSW/CASES.json')['cases'][0]
    case['engineering_only']=True
    model=Model();info=model.prepare(case);requests={};caps=[]
    initial=read(PAIR/'DSW/cases'/case['token']/'initial/COMPLETE.json')
    for entry in initial['caps']:
        d=read(entry['path']);cap=d['cap'];assert len(d['gradients'])==4 and min(d['gradients'])>0
        parameters=np.load(d['artifact']['path'])['parameters']
        assert np.linalg.norm(parameters[-1])>0
        changed,stat=model.edit(torch.tensor(parameters[-1],device='cuda'),cap)
        assert 0<stat['relative_edit']<=cap+1e-7
        assert torch.equal(changed[0,~model.mask],model.z[0,~model.mask])
        requests[cap]=np.load(d['selected_artifact']['path'])['request_delta']
        caps.append(dict(cap=cap,last_step_relative_edit=stat['relative_edit'],unselected_gradient_nonzero=True,padding_unchanged=True))
    with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        warm=optimize(model,case,pool,PAIR/'DSW/warm_start_independent_v1'/case['token'],steps=4,initial=requests,lr_factor=.125)
    for entry in warm['caps']:
        d=read(entry['path']);old=read(PAIR/'DSW/cases'/case['token']/'initial'/f'cap{d["cap"]:g}/COMPLETE.json')
        assert abs(d['scores'][0]['selection_objective']-old['selected']['selection_objective'])<1e-8
        assert d['selected']['selection_objective']>=old['selected']['selection_objective']-1e-8
    model.verify()
    save(ROOT/'resources/S216_PAIRING_DSW_ACCEPTANCE_V1.json',dict(status='PASS_S216_FRESH_IL_SYNTHETIC_GT_OPTIMIZATION_DSW',
        native_error=info['native_error'],caps=caps,initial=ref(PAIR/'DSW/cases'/case['token']/'initial/COMPLETE.json'),
        warm=ref(PAIR/'DSW/warm_start_independent_v1'/case['token']/'COMPLETE.json'),
        five_noise_transfer=True,official_v2_SYNTHETIC=True,no_original_human_exemption=True,
        not_a_qualified_training_pair=True,reason='Natural engineering fixture Base is already100; zero improvement is correct',
        actual16_pending=True,formal_budget=dict(initial=24,warm_if_not_high=40,caps=[.005,.02,.1],lr_factors=[.25,.125])))
    print('S216_SYNTHETIC_PAIR_DSW_NATIVE_GRADIENT_CAP_WARM_AND_SCORE_PASS',flush=True)

if __name__=='__main__':main()
