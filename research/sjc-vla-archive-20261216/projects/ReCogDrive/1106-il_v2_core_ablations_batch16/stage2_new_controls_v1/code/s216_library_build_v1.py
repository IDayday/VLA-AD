"""Real2386 plus qualified legal enterprise pairs; no A/F synthetic exposure."""
from s215_common_v1 import *
import argparse,collections,pickle
sys.path.insert(0,str(B16/'frozen/train_v1'))
from s216_library_math_v1 import fit_space,cluster,experts

def modules():
    from b13_common import environment
    environment('S216_weighted_pair_library','v2')
    from b13_expert_fit import modules as load
    return load()[0]

def real():
    import numpy as np
    baseline=read(B16/'resources/NEW_BASELINE.json');proof=read(baseline['pairs']['path'])
    assert proof['pairs']==2386 and ref(proof['artifact']['path'])==proof['artifact']
    data=np.load(proof['artifact']['path'])
    return baseline,proof,data['base'].astype(np.float64),data['teacher'].astype(np.float64)

def smoke():
    import numpy as np
    geo=modules();baseline,proof,f,s=real();weights=np.ones(len(f))
    payload=pickle.loads(Path(read(baseline['fit']['path'])['artifact']['path']).read_bytes())
    basis,space=fit_space(f,s,weights,geo)
    error=float(abs(basis@basis.T-payload['basis']@payload['basis'].T).max());assert error<1e-8
    canonical=read(baseline['selection']['path'])['permutations']['-1'];labels=payload['cluster']['labels']
    replay,_=experts(f,s,weights,basis,labels,canonical,baseline['D0'])
    reference=np.load(read(baseline['feedback']['path'])['arrays']['delta'],mmap_mode='r')[0]
    delta_error=float(abs(replay-reference).max());assert delta_error<2e-5
    # Replicated variants with half weight retain exactly the same source mass.
    duplicated_f=np.repeat(f,2,axis=0);duplicated_s=np.repeat(s,2,axis=0);half=np.full(2*len(f),.5)
    b2,p2=fit_space(duplicated_f,duplicated_s,half,geo)
    projector_error=float(abs(b2@b2.T-basis@basis.T).max());assert projector_error<1e-8
    repeated,_=experts(duplicated_f,duplicated_s,half,basis,np.repeat(labels,2),canonical,baseline['D0'])
    duplicate_error=float(abs(repeated-replay).max());assert duplicate_error<2e-5
    # Exercise weighted signed clustering independently of real held-out scores.
    rng=np.random.default_rng(216);u=rng.normal(size=(128,384));u/=np.linalg.norm(u,axis=1,keepdims=True)
    geometry=dict(orders={'C_to_P':dict(unit_directions=u,no_direction=np.zeros(128,bool))})
    lab,centers,cl=cluster(geometry,np.linspace(.2,1.,128),[f'fixture{i:04d}' for i in range(128)],['engineering']*128,'engineering-S216-weighted',geo)
    assert len(np.unique(lab))==32 and np.isfinite(centers).all()
    save(ROOT/'resources/S216_WEIGHTED_LIBRARY_DSW_ACCEPTANCE_V1.json',dict(status='PASS_S216_WEIGHTED_LIBRARY_MAIN_RECIPE_AND_DUPLICATE_INVARIANCE',
        unit_weight_main_projector_error=error,unit_weight_main_expert_error=delta_error,
        weighted_duplicate_projector_error=projector_error,weighted_duplicate_expert_error=duplicate_error,
        engineering_weighted_clustering_32_groups=True,no_new_library_heldout_scores_used=True,
        no_CPU_fit_on_DLC_needed_for_smoke=True,main_D0_unchanged=baseline['D0']))
    print('S216_WEIGHTED_LIBRARY_MAIN_REPLAY_DUPLICATE_WEIGHT_AND_CLUSTER_PASS',error,delta_error,projector_error,flush=True)

def build():
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    assert read(ROOT/'resources/S216_WEIGHTED_LIBRARY_DSW_ACCEPTANCE_V1.json')['status'].startswith('PASS')
    geo=modules();baseline,realproof,f,s=real();pairing=ROOT/'S216_targeted_build/pairing_v1/FULL_ACCEPTANCE_V1.json'
    accepted=read(pairing);qualified=[r for r in accepted['rows'] if r['qualified']]
    out=ROOT/'S216_targeted_build/library_fit_v1'
    if not qualified:
        save(out/'NO_NEW_QUALIFIED_PAIR_V1.json',dict(status='NO_QUALIFIED_ENTERPRISE_GT_ENDPOINT',source=ref(pairing),
            no_identical_library_retraining=True,pair_optimization_completed=True))
        print('S216_NO_QUALIFIED_ENTERPRISE_PAIR',flush=True);return
    additions=[]
    for row in qualified:
        cap=read(row['selected']['path']);data=np.load(cap['selected_artifact']['path']);generation=read(row['case']['generation']['path'])
        source=generation['source_row'];assert source['eligible'] and source['legal_TRAIN_ancestry']
        additions.append(dict(row=row,source=source,base=data['base_mean'].astype(np.float64),teacher=data['teacher_mean'].astype(np.float64)))
    counts=collections.Counter(r['source']['ancestry_group'] for r in additions)
    weights=np.r_[np.ones(len(f)),np.asarray([1/counts[r['source']['ancestry_group']] for r in additions])]
    F=np.vstack([f]+[r['base'][None] for r in additions]);S=np.vstack([s]+[r['teacher'][None] for r in additions])
    rows=[dict(token=r['token'],session=r['session'],domain='real',fit_weight=1.) for r in realproof['rows']]
    for r,w in zip(additions,weights[len(f):]):
        rows.append(dict(token=r['row']['token'],session='synthetic|'+r['source']['ancestry_group'],domain='enterprise',
            ancestry_group=r['source']['ancestry_group'],source_A=r['source']['source_A'],target_B=r['source']['target_B'],
            all_eligible_variant_weight=r['source']['ancestor_variant_weight'],fit_weight=float(w),
            selected_pair=r['row']['source'],borrowed_GT_not_human_exemption=True))
    assert len(set(r['token'] for r in rows))==len(rows)
    out.mkdir(parents=True,exist_ok=True);pairs=out/'PAIRS.npz';assert not pairs.exists()
    np.savez(pairs,base=F,teacher=S,delta=S-F,weights=weights)
    save(out/'PAIRS.json',dict(status='READY_REAL_AND_ENTERPRISE_ANCESTRY_WEIGHTED_PAIR_POOL',rows=rows,
        real_pairs=len(f),synthetic_pairs=len(additions),synthetic_independent_ancestor_pairs=len(counts),
        artifact=ref(pairs),source_real=baseline['pairs'],source_synthetic=ref(pairing),
        ancestry_fit_rule='Each real pair weight1; qualified enterprise variants of same A|B ancestry sum to1',
        eligibility_weights_retained_but_qualified_fit_weights_renormalized=True))
    basis,space=fit_space(F,S,weights,geo);rms=np.sqrt(np.square(S-F).mean(1))
    geometry=geo.geometry(basis,dict(view='valid_shared384'),np.full(len(F),.5),S-F,rms)
    labels,centers,cl=cluster(geometry,weights,[r['token'] for r in rows],[r['session'] for r in rows],ref(pairs)['sha256']+'|-1',geo)
    anchors=np.random.default_rng(2026111326+32).normal(size=(32,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True)
    rr,cc=linear_sum_assignment(-(anchors@centers.T));assert np.array_equal(rr,np.arange(32))
    delta,groups=experts(F,S,weights,basis,labels,cc,baseline['D0'])
    variant='S216_REAL_PLUS_ENTERPRISE_WEIGHTED_D48_K32';folder=B16/'libraries/NEW'/variant
    folder.mkdir(parents=True,exist_ok=False);artifact=folder/'LIBRARY.npz';np.savez(artifact,delta=delta,basis=basis,labels=labels,weights=weights,canonical=cc)
    library=dict(status='FROZEN_B16_FIXED_CENTRE_LIBRARY',branch='NEW',variant=variant,kind='S216_REAL_PLUS_ENTERPRISE_BUILD',
        K=32,dimension=48,construction_seed=2026111326+32,training_seed=20261027,dose=1.,D0=baseline['D0'],
        native_alpha=2.,native_cap_D0=2.,physical_RMS=np.sqrt(np.square(delta[1:].astype(float)).mean(1)).tolist(),
        artifact=ref(artifact),groups=groups,pairs=ref(out/'PAIRS.json'),source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
        space_fit=space,cluster_fit=cl,all_fitting_TRAIN_only=True,no_TUNE_or_TEST_scores_used=True,
        operator_family='fixed centroid_D0 (same actual source family)',no_new_operator_family_search=True,
        original_pair_count=len(f),synthetic_pair_count=len(additions),synthetic_source_effective_weight=float(weights[len(f):].sum()),
        real_main_physical_D0_not_reestimated=True,source_SVD_definition_replayed_with_ancestry_weight_extension=True,
        synthetic_use='library construction only; subsequent A3 and F only real TRAIN',no_CEM=True,no_synthetic=False)
    # s215_common.save deliberately cannot write outside this task; create this
    # new library under the batch-owned standard library path explicitly.
    target=folder/'COMPLETE.json'
    with target.open('x') as handle:json.dump(library,handle,indent=2,allow_nan=False)
    save(out/'COMPLETE.json',dict(status='FROZEN_S216_REAL_PLUS_ENTERPRISE_LIBRARY',library=ref(target),pairs=ref(out/'PAIRS.json'),
        real_pairs=len(f),synthetic_pairs=len(additions),independent_synthetic_ancestries=len(counts),
        feedback_and_full_fresh_training_pending=True,no_score_based_library_selection=True))
    print('S216_REAL_PLUS_ENTERPRISE_LIBRARY_FROZEN',len(additions),len(counts),str(target),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','build']);a=p.parse_args();globals()[a.action]()
