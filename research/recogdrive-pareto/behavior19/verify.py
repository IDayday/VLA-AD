"""Check public aggregate arithmetic without any driving data."""
import json
from pathlib import Path
def read(name):return json.loads((Path(__file__).parent/(name+'.json')).read_text())
def main():
    assert __debug__
    a=read('results');c=read('matched');b=read('budget');g=read('gap');p=read('goal')
    h=a['hold3'];n=h['n'];m=c['metrics']
    assert (n,h['logs'],h['cities'])==(275,169,4)
    assert all(a[k]['n']==72 for k in ('dev1','dev2','dev3'))
    for stage in [*a.values(),b]:
        assert sum(stage['grades'].values())==sum(stage['modes'].values())==stage['labels']
        assert stage['worst_error']<=1e-6
        for group in ['standalone','previous','union']:
            x=stage[group]
            assert 0<=x['three']<=x['keep_switch']<=min(x['switch'],x['keep'])<=stage['n']
            assert x['keep_switch']<=x['two'] and x['three_modes']<=x['two']
    assert m['via']==h['standalone']and m['stored']==h['previous']
    assert m['via']['keep_switch']-m['coarse']['keep_switch']==c['details']['new_only_pair']-c['details']['oldcoarse_only_pair']==43
    assert b['standalone']['keep_switch']-m['coarse']['keep_switch']==b['discordant']['positive']-b['discordant']['negative']==34
    assert b['candidates']<=c['details']['oldcoarse_proposals']<h['candidates']
    assert [m[x]['excursion']for x in ['coarse','switch_time','lead','via']]==[0,2,5,12]
    assert [m[x]['offset']for x in ['coarse','switch_time','lead','via']]==[0,2,41,79]
    for k,v in g['combined_on_passed'].items():
        assert g['prior_on_passed'].get(k,0)+g['increment'].get(k,0)==v
    assert g['combined_modes']['keep_switch']==137 and g['combined_on_passed']['same_car_follow_or_pass']==7
    assert p['requests']==2*p['frames'] and p['stay']+p['neighbor']==22
    assert p['both']<=min(p['stay'],p['neighbor'])
    print('Aggregate checks passed. Matched holdout',n,'frames.',h['labels'],'labels. No raw log replay in this check.')
if __name__=='__main__':main()
