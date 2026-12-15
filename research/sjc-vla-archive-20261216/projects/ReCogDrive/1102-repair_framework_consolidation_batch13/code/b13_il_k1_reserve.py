"""Prepared reserve: merge native IL's ten fixed centers into one D48 center.

No formal submission here.  A separate activation gate must establish that
planned GPU work finished before the user's minimum-work deadline.
"""
from b13_common import *
import argparse,pickle

BASE=ROOT/'supplement_20261106_e2e/IL_v2_global_center_v2'
FEEDBACK_BASE=BASE/'feedback'
CONTROL_LIBRARY=BASE/'CONTROL_LIBRARY.json'


def prepare():
    environment('reserve_IL_single_center_fit','v2');import numpy as np
    original_selection=read(RUN/'library_search/v1/K10/BANK_SELECTION_CANONICAL.json')
    assert original_selection['families']==['centroid_D0']*10
    source=read(RUN/'expert_fitting/v2/K10/fold-1/COMPLETE.json');assert ref(source['artifact']['path'])==source['artifact']
    state=pickle.loads(Path(source['artifact']['path']).read_bytes());pairs=read(source['source']['path'])
    assert pairs['pairs']==2386 and pairs['only_TRAIN'];assert ref(pairs['artifact']['path'])==pairs['artifact']
    with np.load(pairs['artifact']['path']) as z:
        F,S=z['base'],z['teacher'];indices=z['indices'].copy();rms=np.sqrt(np.square(z['delta']).mean(1))
    assert len(F)==2386 and np.array_equal(state['fit_indices'],np.arange(2386))
    B=state['basis'];D0=state['D0'];assert abs(np.median(rms)-D0)<1e-14
    delta=S@B-F@B;unit=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-12)
    center=unit.mean(0);assert np.linalg.norm(center)>1e-12
    q=center/np.linalg.norm(center)*D0*np.sqrt(384.);physical=(2*q)@B.T
    physical*=min(1.,2*D0/max(float(np.sqrt(np.square(physical).mean())),1e-20))
    vectors=np.stack([np.zeros(384),physical]).astype(np.float32)
    artifact=npz(BASE/'FIXED_DIRECTIONS.npz',unit_dose_directions=vectors,fit_pair_global_indices=indices,
        centroid48=q,basis=B)
    atomic(CONTROL_LIBRARY,dict(status='FROZEN_RESERVE_IL_D48_SINGLE_CENTROID',time=stamp(),K=1,rank=48,
        slots=[0,1],families=['centroid_D0'],fit_artifact=artifact,D0=D0,source_pairs=ref(source['source']['path']),
        source_formal_K10=ref(RUN/'library_search/v1/K10/BANK_SELECTION_CANONICAL.json'),pairs=2386,
        alpha=2.,cap_D0=2.,strength=1.5,no_TUNE_TEST_fit=True,
        identical_per_pair_unit_direction_then_mean_definition=True,
        no_claim_about_all_possible_K1_conditional_operators=True),True)
    source_manifest=RUN/'full_feedback/v1/CASES.json'
    atomic(FEEDBACK_BASE/'CASES.json',dict(read(source_manifest),source_manifest=ref(source_manifest),doses=[1.5],K_menu=[1]),True)
    atomic(BASE/'PREPARATION.json',dict(status='PREPARED_RESERVE_IL_NATIVE_SINGLE_CENTER_NOT_FORMAL',time=stamp(),library=ref(CONTROL_LIBRARY),
        physical_unit_RMS=float(np.sqrt(np.square(vectors[1].astype(float)).mean())),
        expected_physical_RMS=2*D0,source_pairs=2386,formal_tasks_submitted=False),True)
    print('RESERVE_IL_SINGLE_CENTER_PREPARED',flush=True)


class Bank:
    def __init__(self,K,fold):
        import numpy as np
        assert K==1 and fold==-1
        source=read(CONTROL_LIBRARY);assert ref(source['fit_artifact']['path'])==source['fit_artifact']
        self.vectors=np.load(source['fit_artifact']['path'])['unit_dose_directions'];assert self.vectors.shape==(2,384)
    def shifts(self,mean,dose=1.5):
        import numpy as np
        return np.float32(dose)*self.vectors


def generate():
    source=ROOT/'frozen_code/r147'
    for original,target in [('b13_il_full384_feedback.py','b13_il_k1_feedback.py'),('b13_il_full384_merge.py','b13_il_k1_merge.py')]:
        text=(source/original).read_text().replace('b13_il_fullspace_control','b13_il_k1_reserve').replace('b13_il_full384_feedback','b13_il_k1_feedback').replace('default=10','default=1')
        path=ROOT/'code'/target;assert not path.exists();compile(text,str(path),'exec');path.write_text(text)
    text=(source/'b13_il_full384_workflow.py').read_text()
    assert 'cfg = dict(template, name=' in text
    text=text.replace('b13_il_fullspace_control','b13_il_k1_reserve').replace('FULL384','K1CENTER').replace('full384','k1center')
    text=text.replace('K10/merged','K1/merged').replace("feedback['K'] == 10","feedback['K'] == 1").replace("model['K'] == 10","model['K'] == 1")
    text=text.replace('cfg = dict(template, name=','cfg = dict(template, K=1, name=').replace('(2, 11, 8, 3)','(2, 2, 8, 3)').replace('candidates=11','candidates=2')
    text=text.replace("space_ablation='same original K10 clusters and frozen centroid family, omit D48 projection only'",
        "expert_count_ablation='all2386 original pairs, same D48 centroid family and amplitude; replace ten clusters by one global center'")
    text=text.replace('formal_D48_ePDMS','formal_K10_ePDMS').replace('delta_D48','delta_K10').replace('combined_IL_supplement_report_still_required','independent_K1_report_still_required')
    path=ROOT/'code/b13_il_k1_workflow.py';assert not path.exists();compile(text,str(path),'exec');path.write_text(text)
    atomic(BASE/'GENERATOR_SPECIALIZATION.json',dict(status='PREPARED_RESERVE_K1_NATIVE_KERNEL_SPECIALIZATION',time=stamp(),
        sources=[ref(source/p) for p in ['b13_il_full384_feedback.py','b13_il_full384_merge.py','b13_il_full384_workflow.py']],
        outputs=[ref(ROOT/'code'/p) for p in ['b13_il_k1_feedback.py','b13_il_k1_merge.py','b13_il_k1_workflow.py']],
        changes=['private K1 paths and fixed center','K1 and two candidate shape assertions','same native IL A3 and official policy scoring math'],
        no_formal_tasks_submitted=True),True)
    print('RESERVE_IL_SINGLE_CENTER_KERNELS_PREPARED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate']);a=p.parse_args();globals()[a.action]()
