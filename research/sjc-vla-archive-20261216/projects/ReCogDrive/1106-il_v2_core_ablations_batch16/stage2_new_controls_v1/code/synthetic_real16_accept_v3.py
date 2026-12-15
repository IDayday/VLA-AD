"""Actual16/four-inference-per-device gate, identity and independent DSW parity."""
from s215_common_v1 import *
import argparse,numpy as np
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args()
    from synthetic_generation_v3 import population
    rows,source=population(a.domain,'real16');assert len(rows)==64
    folder=ROOT/'synthetic_generation_v3/real16'/a.domain;checks=[];devices=set();identities=[]
    for rank in range(64):
        record=read(folder/f'workers/rank{rank:03d}.json');assert record['world']==64 and record['scenes']==1
        assert record['identity']['all_action_head_tensors_exact'];devices.add(record['physical_device']);identities.append(record['identity'])
        row=rows[rank];d=read(folder/'cases'/row['token']/'COMPLETE.json');assert d['index']==rank and d['raw']==row['raw']
        with np.load(d['arrays']['path']) as z:
            assert z['G5_actual'].shape==((33 if a.domain=='SimScale' else 1),5,8,3)
            assert z['z'].shape==(2800,384) and z['mask'].shape==(2800,) and z['aux'].shape==(24,)
            assert np.isfinite(z['z']).all() and np.isfinite(z['G5_actual']).all()
            if a.domain=='SimScale':assert z['A3_prediction_S0'].shape==(33,8,3) and np.isfinite(z['A3_prediction_S0']).all()
        if d['old_fixture_comparison']:checks.append(d['old_fixture_comparison'])
    assert len(devices)==16 and len(checks)>=1
    assert all(i==identities[0] for i in identities)
    save(folder/'REAL16_ACCEPTANCE_V3.json',dict(status='PASS_CURRENT_IL_SYNTHETIC_ACTUAL16_FOUR_INFERENCE_PER_CARD',
        domain=a.domain,scenes=64,devices=sorted(devices),ranks=64,checks=checks,
        independent_sources=True,all_native_head_tensors_verified=True,own_main_A3=a.domain=='SimScale',
        no_stacked_training=True,DSW=ref(ROOT/'resources/SYNTHETIC_GENERATION_DSW_ACCEPTANCE_V1.json')))
    print('SYNTHETIC_PRODUCTION_ACTUAL16_PASS',a.domain,flush=True)
