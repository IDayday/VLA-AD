"""Independent complete-population acceptance and paired-session outcome analysis."""
from b19_common import *
import argparse

def interval(delta,sessions):
    import numpy as np
    labels=sorted(set(sessions));where={s:i for i,s in enumerate(labels)};groups=np.array([where[s] for s in sessions]);sums=np.bincount(groups,weights=delta,minlength=len(labels));counts=np.bincount(groups,minlength=len(labels))
    rng=np.random.default_rng(20261027);draws=[]
    for _ in range(2000):
        ix=rng.integers(len(labels),size=len(labels));draws.append(float(sums[ix].sum()/counts[ix].sum()))
    return np.percentile(draws,[2.5,97.5]).tolist()

def main(branch):
    import numpy as np
    root=branch_root(branch);cfgpath=ROOT/f'configs/{branch}_K32_L1_S20261027.json';cfg=read(cfgpath)
    assert cfg['seed']==20261027 and cfg['K']==32 and cfg['lambda_fixed']==1. and cfg['course']=='DIRECT3'
    scorer=root/'workflow/scorers'/cfg['name']/'formal';done=read(scorer/'COMPLETE.json')
    assert not done['engineering_only'];selection=read(scorer/'SELECTION.json');assert not selection['uses_TEST']
    epoch=selection['epoch'];assert epoch==done['main_epoch'] and epoch in range(5)
    assert read(root/'acceptance/A3_FORMAL_V1.json')['status']=='PASS_B19_OWN_A3_FORMAL'
    feedback=read(cfg['feedback']);meta=read(NV/'resources/DATA.json');baseline=read(root/'base/BASELINE.json')
    assert feedback['scenes']==115434 and feedback['K']==32 and feedback['dose']==1.
    terms=np.load(feedback['arrays']['terms'],mmap_mode='r');edges=np.load(feedback['arrays']['edge'],mmap_mode='r');previous=np.load(feedback['previous'])
    import importlib.util
    source=B16/'frozen/train_v1/b13_v2_policy_math.py'
    # Math imports only common primitives; no scoring environment or mutable Base is consulted.
    setup('final_results/'+branch,'v2')
    spec=importlib.util.spec_from_file_location('b19_independent_policy_math',source);math=importlib.util.module_from_spec(spec);spec.loader.exec_module(math)
    rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        receipt=scorer/f'epoch{epoch}/evaluation/{pop}/COMPLETE.json';d=read(receipt);assert d['scenes']==len(meta['indices'][pop])
        assert d['ordinary'] and d['single_front'] and d['exact_selected_policy_EC'] and not d['engineering_only']
        assert ref(d['result']['path'])==d['result'];z=np.load(d['result']['path']);ids=z['indices']
        assert np.array_equal(ids,np.array(meta['indices'][pop])) and z['selected_per_noise'].shape==(len(ids),5)
        truth=read(baseline['populations'][pop]['summary']['path']);expected=np.load(truth['result']['path'])
        assert expected.shape==z['Base_per_noise'].shape and np.max(abs(expected-z['Base_per_noise']))<1e-8
        lookup={int(i):j for j,i in enumerate(ids)};prev=np.array([lookup.get(int(previous[i]),-1) for i in ids])
        choice=z['choice'];assert choice.shape==(len(ids),) and np.all((choice>=0)&(choice<=32))
        assert np.array_equal(choice,z['scores'].argmax(1))
        actual=math.compose(terms[ids],edges[ids],prev,choice)
        assert np.max(abs(actual-z['selected_per_noise']))<1e-8 and abs(actual.mean()-d['ePDMS'])<1e-9
        base=expected.mean(1);value=actual.mean(1);delta=value-base;sessions=[meta['rows'][int(i)]['session'] for i in ids]
        groups=[]
        for label,take in [('Base<70',base<70),('Base70–90',(base>=70)&(base<=90)),('Base>90',base>90)]:
            n=int(take.sum());groups.append(dict(group=label,scenes=n,Base=float(base[take].mean()) if n else None,
               ordinary=float(value[take].mean()) if n else None,delta=float(delta[take].mean()) if n else None,
               whole_population_contribution=float(delta[take].sum()/len(ids))))
        oracle=next(r for r in feedback['rows'] if r['population']==pop)
        assert abs(oracle['Base_ePDMS']-expected.mean())<1e-8
        rows.append(dict(population=pop,scenes=len(ids),epoch=epoch,Base_ePDMS=float(base.mean()),ordinary_ePDMS=float(value.mean()),
             gain=float(delta.mean()),Oracle_ePDMS=oracle['Oracle_ePDMS'],Oracle_gain=oracle['delta'],
             relative_to_original_IL_TEST=float(value.mean()-86.30030967784087) if pop=='TEST' else None,
             relative_to_frozen_main_TEST=float(value.mean()-91.03649903172263) if pop=='TEST' else None,
             fixed_choice_five_noises=True,per_noise=actual.mean(0).tolist(),Base_selected_fraction=float((choice==0).mean()),
             choice_counts=np.bincount(choice,minlength=33).tolist(),session_bootstrap_gain_CI95=interval(delta,sessions),
             increased_scenes=int((delta>1e-8).sum()),decreased_scenes=int((delta< -1e-8).sum()),groups=groups,evidence=ref(receipt)))
    initial=read(root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json');A64=read(root/'pairs/FULL_A64_ACCEPTANCE_V1.json');pairs=read(root/'expert_fitting/PAIRS.json')
    summary=dict(status='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE',branch=branch,training_seed=20261027,
         single_training_seed=True,config=ref(cfgpath),Base=ref(root/'base/COMPLETE.json'),F_selection=ref(scorer/'SELECTION.json'),
         TUNE_selected_epoch=epoch,scorer=ref(scorer/f'epoch{epoch}/weights.pt'),rows=rows,
         failures=initial['scenes'],initial_qualified=initial['qualified'],A64_attempted=A64['scenes'],
         final_pairs=pairs['pairs'],A64_added=pairs['A64_added'],library=ref(root/'library/COMPLETE.json'),
         no_claim_of_training_seed_variance=True,original_Base_historical_TEST_selected=True,
         exact_ordinary_mixed_policy_recomputed=True,only_batch19_tasks_managed=True)
    save(root/'acceptance/FULL_RESULTS_V1.json',summary)
    print('B19_BRANCH_FULL_ACCEPTED',branch,epoch,rows[-1]['ordinary_ePDMS'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
