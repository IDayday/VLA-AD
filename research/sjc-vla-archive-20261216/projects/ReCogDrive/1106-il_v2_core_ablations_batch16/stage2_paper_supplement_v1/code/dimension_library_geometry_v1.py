"""Read-only physical-library diagnostic; no labels or new model selection."""
from comprehensive_data_v1 import *
import numpy as np
if __name__=='__main__':
    base=read(B16/'resources/NEW_BASELINE.json');feedback=read(base['feedback']['path'])
    main=np.asarray(np.load(feedback['arrays']['delta'],mmap_mode='r')[0,1:],np.float64)
    import pickle
    payload=pickle.loads(Path(read(base['fit']['path'])['artifact']['path']).read_bytes());basis=payload['basis']
    def describe(d,dimension,source):
        assert d.shape==main.shape
        lengths=np.linalg.norm(d,axis=1);main_length=np.linalg.norm(main,axis=1)
        cosine=(d*main).sum(1)/np.maximum(lengths*main_length,1e-20)
        s=np.linalg.svd(d,compute_uv=False);rank=int((s>s[0]*1e-6).sum())
        residual=d-(d@basis)@basis.T
        return dict(dimension=dimension,source=source,bank_rank_at_relative_1e6=rank,
            mathematical_rank_upper_bound=min(dimension,32),
            physical_RMS=np.sqrt(np.square(d).mean(1)).tolist(),
            matched_expert_cosine_min=float(cosine.min()),matched_expert_cosine_mean=float(cosine.mean()),
            maximum_expert_difference_RMS=float(np.sqrt(np.square(d-main).mean(1)).max()),
            mean_expert_difference_RMS=float(np.sqrt(np.square(d-main).mean(1)).mean()),
            bank_energy_outside_original_D48_fraction=float(np.square(residual).sum()/np.square(d).sum()),
            unique_float32_experts=int(len(np.unique(d.astype(np.float32),axis=0))))
    rows=[describe(main,48,base['feedback'])]
    graphs=[B16/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json',B16/'resources/DIMENSION123_TASK_GRAPH_V1.json']
    for graph in graphs:
        if not graph.exists():continue
        for item in read(graph)['models']:
            if item['kind']!='A2_DIMENSION':continue
            lib=read(item['library']['path']);assert lib['source_baseline']==ref(B16/'resources/NEW_BASELINE.json')
            x=np.load(lib['artifact']['path']);d=np.asarray(x['delta'][1:],np.float64)
            rows.append(describe(d,item['dimension'],item['library']))
    rows.sort(key=lambda r:r['dimension'])
    out=ROOT/'analysis/DIMENSION_LIBRARY_GEOMETRY_V1.json';out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x')as f:json.dump(dict(status='COMPLETE_PHYSICAL_FIXED_LIBRARY_GEOMETRY_DIAGNOSTIC',rows=rows,
        no_TRAJECTORY_or_PDMS_label_used=True,no_new_model_or_library_selected=True,
        interpretation='A bank of32 fixed384-vectors has output rank at most32 even without a prior subspace. This does not say fitting D48 has no effect; inspect actual changes.',
        rank_tolerance_is_descriptive_not_a_new_SVD_fitting_cutoff=True),f,indent=2)
    print('DIMENSION_FIXED_LIBRARY_GEOMETRY_COMPLETE',[(r['dimension'],round(r['matched_expert_cosine_mean'],6),r['bank_rank_at_relative_1e6']) for r in rows],flush=True)
