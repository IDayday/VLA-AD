"""Pair the two deployed human-reference settings across their complete native rosters."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from six_components import T, rows


def read(path):
    return json.loads(path.read_bytes())


def stamp(path):
    with path.open('rb') as stream:
        return {'path':str(path.relative_to(T)),'sha256':file_digest(stream,'sha256').hexdigest()}


def main():
    common=T/'delivery/edge-g2-ab-human/shared-models.json'
    roles=read(common)['roles']
    a,b=roles['A'].removeprefix('human-six-'),roles['B']
    root=T/'runtime/edge-target-explore/human-same-anchor-ab'
    accepted=root/'selected-transfer'
    location=T/'runtime/edge-external/proposal-ensemble-exact-cpu/official/TEST'
    native_a={'v1':root/'initial/TEST/v1','v2':accepted/'v2'}
    take_b=rows(location/'native-v2',b)[0]
    tokens=sorted(take_b)
    groups,ids,counts=np.unique([take_b[t]['log_name'].rsplit('_',2)[0] for t in tokens],return_inverse=True,return_counts=True)
    assert len(groups)==44 and len(tokens)==12146
    samples=np.random.default_rng(271769).multinomial(44,np.full(44,1/44),size=10000)
    out={}
    a_files=set();b_files=set()
    for protocol,adir in native_a.items():
        ar=read(adir/'complete.json')
        name=a if a in ar['models'] else roles['A']
        left,lscore,lhash=rows(adir,name)
        right,rscore,rhash=rows(location/('native-'+protocol),b)
        assert set(left)==set(right)==set(tokens)
        differences=np.array([100*(float(left[t]['score'])-float(right[t]['score'])) for t in tokens])
        assert abs(lscore-rscore-differences.mean())<1e-8
        boot=(samples@np.bincount(ids,weights=differences))/(samples@counts)
        out[protocol]={'A':lscore,'B':rscore,'difference_A_minus_B':float(differences.mean()),
                       'ci95':np.quantile(boot,[.025,.975]).tolist(),'population':len(tokens),'recordings':len(groups),
                       'native':[stamp(adir/'complete.json'),stamp(location/('native-'+protocol)/'complete.json')]}
        a_files.add(lhash);b_files.add(rhash)
    assert len(a_files)==len(b_files)==1
    hard=read(accepted/'navhard-accepted.json')['rows'][a]['NavHard_minus_B']
    hug=read(accepted/'hug-accepted.json')['A_minus_fixed_native_comparators'][b]['all']['observed']
    waymo=read(accepted/'waymo-role-pairs.json')['subsets']['paired']['paired'][b+' minus '+roles['A']]
    out['NavHard']={'difference_A_minus_B':hard['value'],'ci95':hard['ci95'],'population':225,'recordings':34,'native':stamp(accepted/'navhard-accepted.json')}
    out['HUGSIM']={'difference_A_minus_B':hug['value'],'ci95':hug['reconstruction_ci95'],'population':436,'reconstructions':81,'first_executions':True,'native':stamp(accepted/'hug-accepted.json')}
    out['WOD']={'difference_A_minus_B':-waymo['RFS_difference'],'ci95':[-v for v in reversed(waymo['ci95'])],'frames':479,'sequences':478,'native':stamp(accepted/'waymo-role-pairs.json')}
    dest=T/'results/evening-scorecard/closed-deployment/human-role-contrasts.json'
    dest.write_text(json.dumps({'roles':roles,'readout_manifest':stamp(common),'same_real_navtest_forecasts_in_both_protocols':True,
                               'bootstraps_NAVTEST':10000,'seed_NAVTEST':271769,'contrasts':out},indent=2)+'\n')
    print({k:(v['difference_A_minus_B'],v['ci95']) for k,v in out.items()})

if __name__=='__main__':
    main()
