"""Correct old K1 descriptor summaries while preserving all numerical assets."""
from b13_common import *
import argparse

BASE=ROOT/'stage10_single_expert_control_v1'
OUT=BASE/'summary_correction_v1'


def summary(raw,indices):
    import numpy as np
    values=np.asarray(raw[indices,...,0]);assert values.shape==(len(indices),2,5)
    scores=values.mean(2)*100
    return dict(Base_PDMS=float(scores[:,0].mean()),Oracle_PDMS=float(scores.max(1).mean()),forced_expert_PDMS=float(scores[:,1].mean()))


def selftest():
    import numpy as np
    x=np.zeros((7,16,5,7),np.float64)
    for i in range(7):
        for k in range(16):
            for n in range(5):x[i,k,n,0]=(10+i*3+k+n)/100
    ids=[1,3,6];cols=[0,1];selected=x[:,cols]
    result=summary(selected,ids)
    reference=[]
    for i in ids:
        reference.append([sum(float(x[i,k,n,0]) for n in range(5))/5*100 for k in cols])
    assert abs(result['Base_PDMS']-sum(v[0] for v in reference)/3)<1e-12
    assert abs(result['Oracle_PDMS']-sum(max(v) for v in reference)/3)<1e-12
    assert abs(result['forced_expert_PDMS']-sum(v[1] for v in reference)/3)<1e-12
    assert x[ids][:,cols,:,0].shape==(2,len(ids),5)
    return dict(status='PASS_B13_K1_SUMMARY_SCENE_CANDIDATE_AXIS_GUARD',time=stamp(),
        reference_from_independent_python_loops=True,correct_shape=[len(ids),2,5],old_shape=[2,len(ids),5],synthetic_only=True)


def correct(a):
    import numpy as np
    check_code();atomic(OUT/'MATH_GATE.json',selftest(),True)
    full=read(BASE/'feedback/full/merged/COMPLETE.json');truth=np.load(full['components_path'],mmap_mode='r')
    delta=np.load(full['delta_path'],mmap_mode='r');teacher=np.load(full['teacher_final']['path']);meta=read(BASE/'CASES.json')
    assert truth.shape==(115434,16,5,7) and len(full['menu'])==15
    samples=np.array([meta['indices'][pop][i] for pop in ['TRAIN','TUNE','TEST'] for i in [0,len(meta['indices'][pop])//2,-1]])
    records=[]
    for j,item in enumerate(full['menu']):
        label={1.:'L1',1.5:'L15',2.:'L2'}[item['dose']];name=item['operator']+'_'+label
        oldpath=BASE/f'libraries/{name}/COMPLETE.json';oldref=ref(oldpath);old=read(oldpath);cols=[0,j+1]
        assert old['K']==1 and old['scenes']==115434 and old['superset_columns']==cols
        raw=np.load(old['components_path'],mmap_mode='r');dd=np.load(old['delta_path'],mmap_mode='r')
        tt=np.load(old['teacher_final']['path']);assert np.array_equal(tt['indices'],teacher['indices'])
        assert np.array_equal(tt['final_states'],teacher['final_states'][:,cols])
        for start in range(0,115434,4096):assert np.array_equal(raw[start:start+4096],truth[start:start+4096][:,cols])
        assert np.array_equal(dd[samples],delta[samples][:,cols])
        rows=[]
        for pop in ['TRAIN','TUNE','TEST']:
            ids=meta['indices'][pop];values=summary(raw,ids)
            expected_Base=float(np.asarray(truth[ids,0,:,0]).mean()*100)
            assert abs(values['Base_PDMS']-expected_Base)<1e-10 and values['Base_PDMS']<=values['Oracle_PDMS']<=100
            rows.append(dict(population=pop,scenes=len(ids),**values))
        new=dict(old,rows=rows,summary_erratum=dict(original_descriptor=oldref,
            corrected_field='rows',raw_arrays_unchanged=True,producer=ref(Path(__file__).resolve())))
        path=OUT/f'libraries/{name}/COMPLETE.json';atomic(path,new,True);assert ref(oldpath)==oldref
        records.append(dict(name=name,original=oldref,corrected=ref(path),original_rows=old['rows'],corrected_rows=rows,
            all_components_and_teacher_states_match_superset=True,delta_samples_match_superset=True))
        print(name,'corrected TEST Oracle',rows[-1]['Oracle_PDMS'],flush=True)
    consumers=[ROOT/'frozen_code/r126'/n for n in ['b13_il_core.py','b13_v1_score.py','b13_k1_workflow.py']]
    atomic(OUT/'ACCEPTANCE.json',dict(status='PASS_B13_K1_LIBRARY_SUMMARY_CORRECTION_ONLY',time=stamp(),records=records,
        math_guard=ref(OUT/'MATH_GATE.json'),source=ref(BASE/'feedback/full/merged/COMPLETE.json'),
        cause='Mixed advanced NumPy indexing moved candidate axis in metadata rows only',
        raw_arrays_and_frozen_descriptors_configs_weights_unchanged=True,
        training_and_scoring_use_arrays_not_descriptor_rows=True,consumer_sources=[ref(p) for p in consumers],
        ordinary_scores_not_available_or_used_to_change_any_experiment=True),True)
    print('K1_ALL_FIFTEEN_SUMMARIES_CORRECTED_WITHOUT_NUMERICAL_RECOMPUTE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();correct(None)
