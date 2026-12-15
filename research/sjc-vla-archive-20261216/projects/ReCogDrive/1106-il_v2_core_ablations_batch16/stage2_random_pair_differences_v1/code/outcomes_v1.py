"""Fixed Base-quality cohorts for each accepted random bank; no new inference."""
from report_v1 import *
import numpy as np
A9=B16/'stage2_random_group_free_v1'
def one(scope,model):
    cfg=read(model['config']);accepted=B16/'accepted'/(cfg['name']+'.json');data=read(accepted)
    assert data['status']=='PASS_B16_FULL_ORDINARY_SELECTED_POLICY';rows=[]
    for pop in ['TRAIN','TUNE','TEST']:
        metric=data['population_metrics'][pop];proof=read(metric['source']['path']);z=np.load(proof['result']['path'])
        base=z['Base_per_noise'].mean(1);ordinary=z['selected_per_noise'].mean(1);delta=ordinary-base
        assert len(base)==dict(TRAIN=85813,TUNE=17475,TEST=12146)[pop]
        assert abs(delta.mean()-metric['delta'])<1e-9
        groups=[]
        for name,take in [('Base<70',base<70),('Base70–90',(base>=70)&(base<=90)),('Base>90',base>90)]:
            groups.append(dict(group=name,scenes=int(take.sum()),Base=float(base[take].mean()) if take.any() else None,
                ordinary=float(ordinary[take].mean()) if take.any() else None,
                within_group_delta=float(delta[take].mean()) if take.any() else None,
                full_population_contribution=float(delta[take].sum()/len(base))))
        assert abs(sum(g['full_population_contribution'] for g in groups)-metric['delta'])<1e-9
        rows.append(dict(population=pop,scenes=len(base),Base_selected_fraction=float((z['choice']==0).mean()),
            increased_scenes=int((delta>1e-8).sum()),decreased_scenes=int((delta< -1e-8).sum()),
            ordinary_ePDMS=float(ordinary.mean()),gain=float(delta.mean()),groups=groups,evaluation=metric['source']))
    p=scope/'analysis/outcomes'/f'C{model["construction_seed"]}.json'
    if p.exists():
        assert read(p)['accepted_model']==ref(accepted);return
    write(p,dict(status='PASS_FIXED_BASE_QUALITY_COHORTS_FROM_COMPLETE_TRUE_POLICY',time=stamp(),construction_seed=model['construction_seed'],
        accepted_model=ref(accepted),rows=rows,groups_fixed_by_five_noise_Base_mean=True,
        not_a_new_inference_or_training_experiment=True,EC_neighbours_can_change_quality_even_when_current_scene_keeps_Base=True))
    print('B16_RANDOM_FRONTENDS_FIXED_COHORTS_PASS',scope.name,model['construction_seed'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['A8','A9','all'],default='all');a=p.parse_args()
    for scope in ([ROOT] if a.scope=='A8' else [A9] if a.scope=='A9' else [ROOT,A9]):
        for m in read(scope/'resources/MODELS_V1.json')['models']:one(scope,m)
if __name__=='__main__':main()
