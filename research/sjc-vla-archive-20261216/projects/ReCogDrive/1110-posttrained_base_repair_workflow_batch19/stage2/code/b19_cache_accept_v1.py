"""Independent actual16 cache check against raw-input DSW proof and all worker identities."""
from b19_common import *
import argparse

def main(branch):
    import numpy as np
    root=branch_root(branch);proof=read(root/'input_cache_post/v1/REAL16_GATE.json')
    assert proof['status']=='PASS_B19_POST384_REAL16' and proof['scenes']==64 and len(proof['shards'])==32
    mapping=np.load(proof['mapping']);checks=[];devices=set()
    for p in proof['shards']:
        d=read(Path(p)/'COMPLETE.json');assert d['world']==32 and d['language_recomputed'] and d['scenes']==2
        assert d['device_name']=='PPU-ZW810E';devices.add(d['physical_device'])
        for name,shape in [('z',(2,2800,384)),('mask',(2,2800)),('aux',(2,24))]:
            a=np.load(Path(p)/(name+'.npy'),mmap_mode='r');assert a.shape==shape and np.isfinite(a).all()
    assert len(devices)==16
    dsw=read(root/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json')
    assert dsw['status']=='PASS_B19_UPDATED_BASE_DSW_CHAIN_GRADIENT_OWN_NEIGHBOR_V2'
    cases=read(root/'pairs/CASES.json')['cases'][:2]
    for case in cases:
        rank,offset=map(int,mapping[case['global_index']]);folder=Path(proof['shards'][rank])
        for name in ['z','mask','aux']:
            a=np.load(folder/(name+'.npy'),mmap_mode='r')[offset]
            b=np.load(root/'input_cache_post/v1/DSW/cases'/case['token']/(name+'.npy'))
            assert np.array_equal(a,b),(case['token'],name,float(np.max(abs(a.astype(float)-b))))
        checks.append(case['global_index'])
    save(root/'acceptance/LANGUAGE_POST384_REAL16_V1.json',dict(status='PASS_B19_S2_LANGUAGE_POST384_ACTUAL16',
        devices=sorted(devices),workers=32,scenes=64,all_finite=True,DSW_exact_post_mask_aux_indices=checks,
        source=ref(root/'input_cache_post/v1/REAL16_GATE.json'),DSW_source=ref(root/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json'),time=stamp()))
    print('B19_S2_POST_CACHE_ACTUAL16_PASS',branch,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--branch',required=True,choices=BRANCHES);main(p.parse_args().branch)
