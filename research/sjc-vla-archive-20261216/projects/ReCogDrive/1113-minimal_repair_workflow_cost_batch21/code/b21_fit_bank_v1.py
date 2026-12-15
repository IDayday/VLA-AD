"""Two independent fixed-algorithm libraries; no search, OOF, or operator fitting menu."""
from b21_common_v1 import *
import argparse,resource

def fit(group,pairs_manifest=None,output=None):
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    manifest=Path(pairs_manifest or ROOT/group/'pairs/PAIRS.json');proof=read(manifest);z=np.load(proof['artifact']['path']);rows=proof['rows']
    assert proof['group']==group and proof['only_TRAIN'] and len(rows)==(2386 if group=='G1_FULL_REFERENCE' else 2369)
    spec=read(REPRO/'METHOD_SPEC.json');original_identity=spec['clustering_fit_identity']
    if group=='G1_FULL_REFERENCE':
        for key,item in spec['paired_array_content'].items():assert hashlib.sha256(np.ascontiguousarray(z[key]).tobytes()).hexdigest()==item['sha256']
        fit_identity=original_identity
    else:
        assert proof['initial_only'];fit_identity=hashlib.sha256((proof['artifact']['sha256']+'|-1').encode()).hexdigest()
    path=W/'1024-representation_distillation_diagnosis_batch5/stage2/offline_library/code';sys.path.insert(0,str(path));import ol_l1_geometry_v1 as geo
    geo.K_MENU=tuple(range(1,33));begin=time.perf_counter();cpu=time.process_time()
    f=z['base'].astype(np.float64);s=z['teacher'].astype(np.float64);d=s-f;rms=np.sqrt(np.square(d).mean(1))
    space=geo.fit_space(f,s,rms,'D','valid_shared384',48);assert space['status']=='VALID_SPACE';basis=space['basis']
    geometry=geo.geometry(basis,dict(view='valid_shared384'),np.full(len(f),.5,np.float64),d,rms)
    cluster=geo.cluster(geometry,'C_to_P',32,[r['token'] for r in rows],[r['session'] for r in rows],fit_identity)
    assert cluster['status']=='VALID_DIRECTION_CLUSTER'
    anchors=np.random.default_rng(2026111326+32).normal(size=(32,384));anchors/=np.linalg.norm(anchors,axis=1,keepdims=True)
    ii,canonical=linear_sum_assignment(-(anchors@cluster['centers'].T));assert np.array_equal(ii,np.arange(32))
    D0=float(np.median(rms));physical=[np.zeros(384)]
    for k in canonical:
        idx=np.flatnonzero(cluster['labels']==k);difference=s[idx]@basis-f[idx]@basis
        unit=difference/np.maximum(np.linalg.norm(difference,axis=1,keepdims=True),1e-12)
        center=unit.mean(0);q=center/max(float(np.linalg.norm(center)),1e-12)*D0*np.sqrt(384.)
        v=(2*q)@basis.T;v*=min(1.,2*D0/max(float(np.sqrt(np.square(v).mean())),1e-20));physical.append(v)
    physical=np.asarray(physical,np.float32)
    if group=='G1_FULL_REFERENCE':
        frozen=np.load(REPRO/'FROZEN_BANK_NUMERIC.npz')
        assert np.array_equal(physical,frozen['delta']);assert np.array_equal(cluster['labels'],frozen['cluster_labels'])
        assert np.array_equal(canonical,frozen['canonical_to_original_cluster']);assert np.max(abs(basis-frozen['basis']))<1e-10
    cost=dict(wall_seconds=time.perf_counter()-begin,CPU_seconds=time.process_time()-cpu,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        allocated_GPU_count=0,CPU_only=True,fit_pairs=len(f),SVD_input_shape=list(d.shape),sphere_clustering_restarts=20,
        maximum_Lloyd_iterations=300,selected_restart=cluster['selected_restart'],updated_gradient_parameters=0,
        no_MLP_OT_or_operator_search=True)
    dest=Path(output or ROOT/group/'library/v1');dest.mkdir(parents=True,exist_ok=True)
    from b21_pair_worker_v1 import artifact
    bank=artifact(dest/'BANK.npz',basis=basis,cluster_labels=cluster['labels'],canonical_to_original_cluster=canonical,delta=physical)
    proof=dict(status='FROZEN_B21_FIXED_DIRECTION_K32_LIBRARY',time=stamp(),group=group,artifact=bank,pairs=len(f),D=48,K=32,dose=1.,native_alpha=2.,native_cap_D0=2.,D0=D0,
        input_pairs=ref(manifest),clustering_fit_identity=fit_identity,frozen_original_identity_used_only_for_content_exact_G1=group=='G1_FULL_REFERENCE',
        G1_bank_bit_exact=group=='G1_FULL_REFERENCE',cluster_sizes=np.bincount(cluster['labels'],minlength=32).tolist(),
        complete_fixed_algorithm_cost=cost,source_geometry=ref(path/'ol_l1_geometry_v1.py'),TRAIN_only=True,no_CEM=True,no_synthetic=True)
    save(dest/'COMPLETE.json',proof);print('B21_FIXED_K32_BANK_COMPLETE',group,len(f),D0,cost['wall_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=['G1_FULL_REFERENCE','G2_INITIAL_ONLY']);p.add_argument('--pairs-manifest');p.add_argument('--output');a=p.parse_args();fit(a.group,a.pairs_manifest,a.output)
