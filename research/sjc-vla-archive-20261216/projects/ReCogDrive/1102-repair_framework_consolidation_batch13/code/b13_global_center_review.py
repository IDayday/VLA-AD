"""Independent numerical checks of the refitted one-center IL/v2 control."""
from b13_common import *
import argparse


def review(pool=None):
    import numpy as np
    from b13_il_k1_reserve import BASE,FEEDBACK_BASE,Bank,CONTROL_LIBRARY
    selection=read(CONTROL_LIBRARY);assert selection['pairs']==2386 and selection['rank']==48
    assert selection['no_TUNE_TEST_fit'] and selection['identical_per_pair_unit_direction_then_mean_definition']
    expected=Bank(1,-1).shifts(np.zeros(384),1.5)
    assert np.array_equal(expected[0],np.zeros(384))
    assert abs(np.sqrt(np.square(expected[1].astype(float)).mean())-selection['D0']*3)<1e-6
    if pool is not None:
        cases=read(FEEDBACK_BASE/'CASES.json')['cases'];rows=[];examples=[]
        folder=FEEDBACK_BASE/'K1/formal'
        for rank in range(pool*64,(pool+1)*64):
            root=folder/f'workers/rank{rank:03d}'
            done=root/'COMPLETE.json';live=root/'LIVE.json'
            d=read(done if done.exists() else live)
            assert d.get('done',d.get('scenes',1))>0
            rows.append(dict(rank=rank,receipt=ref(done if done.exists() else live)))
        for rank in range(pool*64,pool*64+8):
            case=cases[rank];p=folder/'cases'/case['token']/'COMPLETE.json';d=read(p)
            assert d['K']==1 and d['doses']==[1.5] and d['library']==ref(CONTROL_LIBRARY)
            with np.load(d['arrays']['path']) as z:
                assert z['trajectories'].shape==(1,2,5,8,3) and z['terms'].shape==(1,2,5,3)
                assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
                assert np.array_equal(z['delta'][0],expected)
                assert np.max(abs(z['conditional_own'][0,0]-case['base_own']))<1e-8
            examples.append(ref(p))
        atomic(BASE/'engineering'/f'FEEDBACK_POOL_{pool}_INITIAL.json',dict(status='PASS_GLOBAL_CENTER_FULL_FEEDBACK_INITIAL',time=stamp(),pool=pool,workers=rows,examples=examples),True)
    else:
        done=read(FEEDBACK_BASE/'K1/merged/v1/L0/COMPLETE.json');arrays=done['arrays'];N=115434
        for key in ['delta','trajectories','terms','components','conditional_own','conditional_marginal']:
            a=np.load(arrays[key],mmap_mode='r');assert a.shape[0]==N and a.shape[1]==2 and np.isfinite(a).all(),key
            if key=='delta':assert np.array_equal(a,np.broadcast_to(expected,(N,2,384)))
        with np.load(done['teacher_final']['path']) as z:
            assert z['final_states'].shape==(32768,2,8,3) and np.isfinite(z['final_states']).all()
        assert read(BASE/'CROSS_POLICY_INDEPENDENT_GATE.json')['status']=='PASS_SUPPLEMENT_IL_SINGLE_CENTER_BOTH_NONBASE_POLICY_EDGES'
        atomic(BASE/'engineering/FULL_ARRAY_AUDIT.json',dict(status='PASS_GLOBAL_CENTER_FULL_ARRAYS_AND_OFFICIAL_CROSS_POLICY',time=stamp(),source=ref(FEEDBACK_BASE/'K1/merged/v1/L0/COMPLETE.json'),scenes=N,candidates=2,teacher_scenes=32768,finite=True,all_physical_deltas_exact=True),True)
    print('GLOBAL_CENTER_REVIEW_PASS',pool,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pool',type=int);review(p.parse_args().pool)
