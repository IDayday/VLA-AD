"""Describe K32 subset libraries without reading quality labels or selecting one."""
from comprehensive_data_v1 import *
import pickle
import numpy as np
from scipy.optimize import linear_sum_assignment

def main():
    baseline=read(B16/'resources/NEW_BASELINE.json')
    feedback=read(baseline['feedback']['path'])
    original=np.asarray(np.load(feedback['arrays']['delta'],mmap_mode='r')[0,1:],np.float64)
    fit=read(baseline['fit']['path'])
    basis=np.asarray(pickle.loads(Path(fit['artifact']['path']).read_bytes())['basis'],np.float64)
    assert original.shape==(32,384) and basis.shape==(384,48)
    assert np.max(abs(basis.T@basis-np.eye(48)))<1e-5
    rows=[]
    for percent in [25,50,75]:
        p=ROOT/f'libraries/S207_P{percent}_K32/COMPLETE.json';lib=read(p)
        assert lib['source_baseline']==ref(B16/'resources/NEW_BASELINE.json')
        with np.load(lib['artifact']['path']) as z:
            current=np.asarray(z['delta'][1:],np.float64);u=np.asarray(z['basis'],np.float64)
        assert current.shape==original.shape and u.shape==basis.shape
        assert np.max(abs(u.T@u-np.eye(48)))<1e-5
        norm=np.linalg.norm(current,axis=1);original_norm=np.linalg.norm(original,axis=1)
        cosine=current@original.T/(norm[:,None]*original_norm[None,:])
        a,b=linear_sum_assignment(-cosine)
        matched=cosine[a,b]
        residual=current-(current@basis)@basis.T
        original_residual=original-(original@u)@u.T
        principal=np.linalg.svd(basis.T@u,compute_uv=False)
        rms=np.sqrt(np.square(current).mean(1))
        assert np.max(abs(rms-np.sqrt(np.square(original).mean(1))))<1e-6
        rows.append(dict(percent=percent,pairs=lib['source_pair_count'],library=ref(p),
            physical_vectors=lib['artifact'],same_physical_RMS=True,
            mean_one_to_one_signed_cosine=float(matched.mean()),
            minimum_one_to_one_signed_cosine=float(matched.min()),
            matched_reference_indices=b.tolist(),
            mean_matched_physical_difference_RMS=float(np.sqrt(np.square(current[a]-original[b]).mean(1)).mean()),
            normalized_subspace_overlap=float(np.square(principal).sum()/48),
            subset_bank_energy_outside_original_D48=float(np.square(residual).sum()/np.square(current).sum()),
            original_bank_energy_outside_subset_D48=float(np.square(original_residual).sum()/np.square(original).sum())))
    output=dict(status='COMPLETE_READONLY_K32_SUBSET_LIBRARY_GEOMETRY',rows=rows,
        original_basis=ref(fit['artifact']['path']),original_fixed_vectors_source=baseline['feedback'],
        no_trajectory_or_quality_labels_read=True,no_new_library_or_model_selected=True,
        matching='One-to-one maximum signed cosine; corrects arbitrary expert indexing only.',
        interpretation='Descriptive physical similarity, not evidence of identical behavior or a causal performance attribution.')
    target=ROOT/'analysis/DATA_SUBSET_LIBRARY_GEOMETRY_V1.json'
    with target.open('x') as f:json.dump(output,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=output['status'],summary=[{k:r[k] for k in ['percent','pairs','mean_one_to_one_signed_cosine','normalized_subspace_overlap']} for r in rows])))

if __name__=='__main__':main()
