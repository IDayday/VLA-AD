"""Only public model identities and pure original-data index metadata are reused."""
from b22_common_v1 import *
import argparse

def main():
    start=time.monotonic();cpu=time.process_time()
    model=read(NV/'il_baseline/resources/MODEL.json');assert sha(model['checkpoint']['path'])==model['checkpoint']['sha256']
    vlm=Path(model['VLM']);files=sorted(vlm.glob('*.safetensors'))+sorted(vlm.glob('*.json'))
    assert files and any(p.suffix=='.safetensors' for p in files)
    save(ROOT/'manifests/ORIGINAL_MODELS_V1.json',dict(status='FROZEN_B22_PUBLISHED_IL_AND_VLM',time=stamp(),IL_checkpoint=model['checkpoint'],VLM=str(vlm),VLM_files=[ref(p) for p in files],old_derived_heads_or_condition_caches_not_used=True))
    source=read(NV/'resources/DATA.json');allowed=['global_index','token','session','log_name','raw_path','frame_index','sensor_root','population','cache','previous','following']
    rows=[{k:row[k] for k in allowed if k in row} for row in source['rows']]
    assert len(rows)==115434 and len({r['token'] for r in rows})==115434
    indices=source['indices'];assert [len(indices[p]) for p in ['TRAIN','TUNE','TEST']]==[85813,17475,12146]
    sets=[{rows[i]['session'] for i in indices[p]} for p in ['TRAIN','TUNE','TEST']]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    save(ROOT/'manifests/DATA_V1.json',dict(status='FROZEN_B22_PURE_METADATA_INDEX',time=stamp(),rows=rows,indices=indices,
        original_index_definition=ref(NV/'resources/DATA.json'),no_cached_features_GT_arrays_policy_trajectories_scores_or_hard_labels=True,
        static_metric_cache_boundary='common official evaluator infrastructure, same G1 boundary, shared separately declared; not a policy-output cache'))
    save(ROOT/'costs/COMMON_METADATA_PREPARATION_V1.json',dict(status='COMPLETE_PURE_METADATA_AND_PUBLIC_WEIGHT_HASHES',time=stamp(),wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,GPU_hours=0,execution_shared=True,each_route_full_required_metadata_cost_accounted=True))
    print('B22_ORIGINAL_IDENTITY_METADATA_READY',flush=True)
if __name__=='__main__':main()
