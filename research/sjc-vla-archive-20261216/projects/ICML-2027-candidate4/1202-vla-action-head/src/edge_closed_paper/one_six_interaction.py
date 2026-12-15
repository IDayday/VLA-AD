"""Estimate change in the interpolation effect when averaging six independent proposals."""
import json
from pathlib import Path
import numpy as np
from six_components import BASE, HARD, OUT, T, rows, number

def main():
    ledger=json.loads((T/'results/evening-scorecard/deployed-hard-controls/native-paired.json').read_bytes())['comparisons']
    roster,_,_=rows(BASE/'native-v2','proposal-ensemble-se2-mean')
    tokens=sorted(roster)
    keys,index=np.unique([roster[t]['log_name'].rsplit('_',2)[0] for t in tokens],return_inverse=True)
    assert len(keys)==44
    boot=np.random.default_rng(271674).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=10000)
    cohorts={}
    for v in ('v1','v2'):
        old=ledger[f'B/{v} minus anchor-bc-mean-hard-control']
        recipes={'one_interpolated':((T/old['left']['receipt']).parent,old['left']['arm']),
                 'one_hard':((T/old['right']['receipt']).parent,old['right']['arm']),
                 'six_interpolated':(BASE/f'native-{v}','proposal-ensemble-se2-mean'),
                 'six_hard':(HARD/v,'six-hard-mean')}
        bank={};hashes={}
        for k,(p,n) in recipes.items():
            data,score,sha=rows(p,n)
            assert set(data)==set(roster)
            bank[k]=data;hashes[k]=sha
        metrics=['score','ego_progress','drivable_area_compliance']
        if v=='v2':
            metrics+=['pdm_score','lane_keeping','two_frame_extended_comfort']
        outcomes={}
        for metric in metrics:
            raw={name:np.array([number(d[t][metric]) for t in tokens]) for name,d in bank.items()}
            good=np.isfinite(raw['one_hard'])
            assert all(np.array_equal(np.isfinite(x),good) for x in raw.values())
            one=100*(raw['one_interpolated']-raw['one_hard'])[good]
            six=100*(raw['six_interpolated']-raw['six_hard'])[good]
            ind=index[good];counts=np.bincount(ind,minlength=len(keys))
            def estimate(x):
                draws=boot@np.bincount(ind,weights=x,minlength=len(keys))/(boot@counts)
                return {'delta':float(x.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
            outcomes[metric]={'n':int(good.sum()),'one':estimate(one),'six':estimate(six),'six_minus_one_interpolation_effect':estimate(six-one)}
        cohorts[v]={'forecasts':hashes,'outcomes':outcomes}
    assert cohorts['v1']['forecasts']==cohorts['v2']['forecasts']
    dest=OUT.with_name('one-six-interpolation-interaction.json')
    dest.write_text(json.dumps({'scope':'post hoc, conditional on these fixed models and the chosen target protocols',
                                'seed':271674,'draws':10000,'paired_recordings':44,'native':cohorts},indent=2)+'\n')
    for v,res in cohorts.items():
        print(v,{k:m['six_minus_one_interpolation_effect'] for k,m in res['outcomes'].items()})
if __name__=='__main__':
    main()

