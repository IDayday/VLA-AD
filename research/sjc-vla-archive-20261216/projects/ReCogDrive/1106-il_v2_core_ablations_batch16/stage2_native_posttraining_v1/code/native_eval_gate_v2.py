from native_common_v1 import *
if __name__=='__main__':
    import numpy as np
    folder=ROOT/'engineering/evaluation/real16_progress/S220/segment00/TUNE';d=read(folder/'generation/COMPLETE.json');assert d['engineering_only'] and d['actual_gpus']==16 and d['scenes']==129
    cases=list((folder/'generation/cases').glob('*/COMPLETE.json'));assert len(cases)==129;errors=[]
    for p in cases:
        row=read(p);a=np.load(row['array']['path']);assert a.shape==(5,8,3) and np.isfinite(a).all()
        old=ROOT/'engineering/evaluation/DSW_progress/S220/segment00/TUNE/generation/cases'/row['token']/'COMPLETE.json'
        if old.exists():
            b=np.load(read(old)['array']['path']);error=float(abs(a-b).max());assert error<2e-4;errors.append(error)
    assert len(errors)==2
    save(ROOT/'acceptance/REAL16_EVALUATION_V2.json',dict(status='PASS_UPDATED_NATIVE_POLICY_FULL16_EVALUATION',scenes=129,noises=5,DSW_parity_scenes=2,maximum_error=max(errors),genuine16=True,engineering_only=True))
    print('NATIVE_EVALUATION_ACTUAL16_PASS',flush=True)
