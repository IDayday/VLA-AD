"""Own qualified pairs -> same normalized paired D48 / C_to_P / centroid K32."""
from b19_common import *
import argparse,pickle

def collect(branch):
    import numpy as np
    root=branch_root(branch); manifest=read(root/'pairs/CASES.json')
    initial=read(root/'pairs/FULL_INITIAL_ACCEPTANCE_V1.json')
    assert initial['status']=='PASS_B19_FULL_INITIAL_GT'
    pending=read(root/'pairs/A64/CASES.json')['cases']
    if pending:assert read(root/'pairs/FULL_A64_ACCEPTANCE_V1.json')['status']=='PASS_B19_FULL_A64_GT'
    rows=[];base=[];teacher=[];sources=[];added=0
    for case in manifest['cases']:
        p=root/'pairs/cases'/case['token']/'COMPLETE.json';d=read(p)
        if not d['high_quality_S0']:
            q=root/'pairs/A64/cases'/case['token']/'COMPLETE.json'
            if q.exists() and read(q)['high_quality_S0']:p=q;d=read(q);added+=1
        if not d['high_quality_S0']:continue
        cap=read(d['best']['path']);assert cap['selected']['conditional_ePDMS']>90 and cap['selected']['population_marginal_scaled']>0
        art=cap['selected_artifact'];assert ref(art['path'])==art
        z=np.load(art['path']);f=z['base_mean'].astype(np.float64);delta=z['effective_delta'].astype(np.float64)
        base.append(f);teacher.append(f+delta);rows.append(case);sources.append(ref(p))
    assert len(rows)>=64 and len({c['session'] for c in rows})>=8,'Insufficient support: no silent rank/K reduction'
    artifact=npz(root/'expert_fitting/PAIRS.npz',base=np.asarray(base),teacher=np.asarray(teacher),
        delta=np.asarray(teacher)-np.asarray(base),indices=np.array([c['global_index'] for c in rows],np.int64))
    save(root/'expert_fitting/PAIRS.json',dict(status='READY_B19_OWN_QUALIFIED_PAIRS',pairs=len(rows),A64_added=added,
        rows=rows,sources=sources,artifact=artifact,only_TRAIN=True,own_updated_Base=True))

def fit(branch):
    setup('library/'+branch,'v2')
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    root=branch_root(branch);p=read(root/'expert_fitting/PAIRS.json');z=np.load(p['artifact']['path']);rows=p['rows']
    lib=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/code'
    sys.path.insert(0,str(lib));import ol_l1_geometry_v1 as geo
    geo.K_MENU=tuple(range(1,33));f=z['base'];s=z['teacher'];d=s-f;rms=np.sqrt(np.square(d).mean(1))
    space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE',space['status']
    B=space['basis'];g=geo.geometry(B,dict(view='valid_shared384'),np.full(len(rows),.5),d,rms)
    identity=hashlib.sha256((p['artifact']['sha256']+'|-1').encode()).hexdigest()
    cl=geo.cluster(g,'C_to_P',32,[r['token'] for r in rows],[r['session'] for r in rows],identity)
    assert cl['status']=='VALID_DIRECTION_CLUSTER',cl['status']
    D0=float(np.median(rms));experts=[]
    for k in range(32):
        ix=np.flatnonzero(cl['labels']==k);assert len(ix)>0
        dd=s[ix]@B-f[ix]@B;unit=dd/np.maximum(np.linalg.norm(dd,axis=1,keepdims=True),1e-12)
        center=unit.mean(0);centroid=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.)
        delta=(2*centroid)@B.T;norm=np.linalg.norm(delta)/np.sqrt(384.);delta*=min(1.,2*D0/max(float(norm),1e-20))
        experts.append(dict(cluster=k,centroid_D0=centroid,delta=delta,qualified_indices=ix,
             sessions=sorted({rows[j]['session'] for j in ix})))
    anchors=np.random.default_rng(2026111326+32).normal(size=(32,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True)
    a,b=linear_sum_assignment(-(anchors@cl['centers'].T));assert np.array_equal(a,np.arange(32))
    delta=np.stack([np.zeros(384,np.float32)]+[experts[int(k)]['delta'].astype(np.float32) for k in b])
    assert delta.shape==(33,384) and np.isfinite(delta).all()
    assert np.max(abs(np.sqrt(np.square(delta[1:].astype(np.float64)).mean(1))-2*D0))<1e-6
    rootfit=root/'expert_fitting';out=rootfit/'PROPOSALS.pkl'
    with out.open('xb') as stream:pickle.dump(dict(basis=B,space=space,cluster=cl,D0=D0,experts=experts,
         canonical_to_original_cluster=b.tolist(),fit_identity=identity),stream,protocol=pickle.HIGHEST_PROTOCOL)
    artifact=npz(root/'library/LIBRARY.npz',delta=delta,basis=B,cluster_labels=cl['labels'],canonical_to_original=b)
    save(root/'library/COMPLETE.json',dict(status='FROZEN_B19_FIXED_CENTRE_LIBRARY',branch=branch,variant='K32_D48_L1',
        K=32,rank=48,dose=1.,native_alpha=2.,native_cap_D0=2.,D0=D0,artifact=artifact,pairs=ref(root/'expert_fitting/PAIRS.json'),
        full_fit=ref(out),cluster_pairs=np.bincount(cl['labels'],minlength=32).tolist(),canonical_to_original=b.tolist(),
        families=['centroid_D0']*32,space='normalized paired difference D48',order='C_to_P',
        normalization='effective valid_shared384 paired difference RMS; same IL/v2 formal K32 math',
        no_CEM=True,no_SYN=True,screening='single enabled family; no family choice or dose screening',
        math_source=ref(lib/'ol_l1_geometry_v1.py'),ordinary_feedback_pending=True))
    print('B19_NEW_K32_LIBRARY_FROZEN',branch,len(rows),D0,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['collect','fit','all']);p.add_argument('--branch',required=True,choices=BRANCHES)
    a=p.parse_args()
    if a.action in ['collect','all']:collect(a.branch)
    if a.action in ['fit','all']:fit(a.branch)
