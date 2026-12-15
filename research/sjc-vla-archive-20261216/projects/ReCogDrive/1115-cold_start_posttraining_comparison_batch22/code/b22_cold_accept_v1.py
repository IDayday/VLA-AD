"""Array and device acceptance, independent of a successful queue exit."""
from b22_common_v1 import *
import argparse

def main(group,scope):
    import numpy as np
    d=read(ROOT/'cold_start'/group/scope/'COMPLETE.json');assert d['group']==group
    ranks=[read(p) for p in d['rank_receipts']];assert len({r['physical_device'] for r in ranks})==16
    seen=[];Base_calls=0;checked=0
    for r in ranks:
        assert r['fresh_original_inputs'] and r['no_historical_features_or_predictions']
        assert r['committed']==r['scenes'];seen+=r['indices'];Base_calls+=r['Base_S0_calls']
        arrays={k:np.load(p,mmap_mode='r') for k,p in r['arrays'].items()}
        assert arrays['z'].shape==(r['scenes'],2800,384) and arrays['aux'].shape==(r['scenes'],24)
        for j,i in enumerate(r['indices'][:2]):
            assert np.isfinite(arrays['z'][j]).all() and np.isfinite(arrays['aux'][j]).all()
            checked+=1
            if scope=='real16':
                golden=next((row for row in read(ROOT/'acceptance/COLD_DSW_V4.json')['rows'] if row['index']==i),None)
                if golden is not None:
                    z=np.load(golden['artifact']['path'])
                    for key in ['z','mask','aux']:
                        error=float(np.max(np.abs(arrays[key][j].astype(np.float64)-z[key].astype(np.float64))));assert error<2e-4,(group,i,key,error)
    assert len(set(seen))==len(seen)==(128 if scope=='real16' else 103288)
    if group.endswith('NAT'):assert Base_calls==0 and all('Base_S0' not in r['arrays'] for r in ranks)
    save(ROOT/'acceptance'/group/('COLD_'+scope.upper()+'_V1.json'),dict(status='PASS_B22_OWN_COLD_'+scope.upper(),time=stamp(),group=group,
        scenes=len(seen),actual_devices=16,world=len(ranks),checked_rows=checked,NAT_has_no_hard_mining_cost=group.endswith('NAT'),
        Base_S0_calls=Base_calls,source=ref(ROOT/'cold_start'/group/scope/'COMPLETE.json')))
    print('B22_COLD_SCIENTIFIC_ACCEPTANCE',group,scope,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True);p.add_argument('--scope',required=True);a=p.parse_args();main(a.group,a.scope)
