"""Read and lock identities before any counted model-building computation."""
from b21_common_v1 import *
import argparse, resource

def main(a):
    import numpy as np
    start=time.monotonic();cpu=time.process_time()
    spec=read(REPRO/'METHOD_SPEC.json')
    data=read(NV/'resources/DATA.json')
    assert [len(data['indices'][p]) for p in ['TRAIN','TUNE','TEST']]==[85813,17475,12146]
    groups=[{data['rows'][i]['session'] for i in data['indices'][p]} for p in ['TRAIN','TUNE','TEST']]
    assert not any(groups[i]&groups[j] for i in range(3) for j in range(i))
    bank=read(B16/'resources/NEW_BASELINE.json')
    assert bank['K']==32 and bank['dose']==1. and bank['seed']==20261027 and bank['no_CEM'] and bank['no_synthetic']
    references={name:dict(path=v['path'],exists=Path(v['path']).is_file(),declared_sha256=v['sha256']) for name,v in spec['artifacts'].items()}
    assert all(x['exists'] for x in references.values())
    pair=spec['artifacts']['paired_arrays']
    assert sha(pair['path'])==pair['sha256']
    z=np.load(pair['path']);numeric={}
    for key,expected in spec['paired_array_content'].items():
        array=z[key];digest=hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        assert digest==expected['sha256'] and list(array.shape)==expected['shape']
        numeric[key]=dict(shape=list(array.shape),dtype=str(array.dtype),content_sha256=digest)
    initial=read(B13/'stage4_v2/pairs/FULL_ACCEPTANCE.json')
    strengthening=read(B13/'stage4_v2/pair_strengthening/A64_WARM/ACCEPTANCE.json')
    archived=[]
    for row in spec['source_files']:
        source=row['archive'];assert sha(source['path'])==source['sha256'];archived.append(source)
    old=read(W/'1110-posttrained_base_repair_workflow_batch19/stage2/acceptance/STAGE2_COMPLETE.json')
    assert old['status']=='PASS_B19_S2_FINAL_DELIVERY' and old['all_seven_required_workflows_complete']
    value=dict(status='PASS_B21_SOURCE_IDENTITIES_AND_DATA_COHORT_INVENTORY',time=stamp(),
        protocol=ref(ROOT/'PLAN.md'),baseline=ref(B16/'resources/NEW_BASELINE.json'),method_spec=ref(REPRO/'METHOD_SPEC.json'),
        data=ref(NV/'resources/DATA.json'),population_counts={p:len(data['indices'][p]) for p in ['TRAIN','TUNE','TEST']},
        sessions_disjoint=True,declared_source_artifacts=references,paired_arrays=pair,pair_numeric=numeric,
        original_cluster_fit_identity=spec['clustering_fit_identity'],
        original_seed_artifact_identity=spec['clustering_source_artifact_seed_identity'],
        initial_pair_acceptance=ref(B13/'stage4_v2/pairs/FULL_ACCEPTANCE.json'),
        initial_acceptance_keys=list(initial),strengthening_acceptance=ref(B13/'stage4_v2/pair_strengthening/A64_WARM/ACCEPTANCE.json'),
        strengthening_keys=list(strengthening),archived_sources=archived,
        B19_all_seven_already_complete=ref(W/'1110-posttrained_base_repair_workflow_batch19/stage2/acceptance/STAGE2_COMPLETE.json'),
        no_training_or_historical_A_F_reuse=True,no_new_GPU_computation=True,
        asset_audit_wall_seconds=time.monotonic()-start,asset_audit_CPU_seconds=time.process_time()-cpu,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        not_a_completed_cost_or_model_reproduction=True)
    target=ROOT/('engineering/ASSET_SMOKE_V1.json' if a.smoke else 'manifests/ASSET_INVENTORY_V1.json')
    save(target,value)
    print('B21_SOURCE_ASSET_INVENTORY_PASS',list(references),numeric['base']['shape'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');main(p.parse_args())
