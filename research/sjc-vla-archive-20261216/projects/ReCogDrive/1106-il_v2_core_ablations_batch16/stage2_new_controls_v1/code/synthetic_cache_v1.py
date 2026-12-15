"""Task-private official v2 caches with verified synthetic metadata, not token length."""
from s215_common_v1 import *
import argparse,concurrent.futures,io,lzma,multiprocessing,pickle
_READY=False
def source_rows(a):
    name='S216_targeted_build' if a.domain=='enterprise' else 'S217_score_aux'
    if a.scope=='formal':
        path=ROOT/name/'ELIGIBILITY_V2.json';proof=read(path)
        return [r for r in proof['records'] if r['eligible']],path
    path=ROOT/name/'audit/DSW/COMPLETE.json';rows=read(path)['records']
    hard={r['token'].split('-')[0] for r in read(NV/'resources/NAVHARD_CASES.json')['cases']}
    selected=[]
    for row in rows:
        r=dict(row)
        if a.domain=='enterprise':
            if not r['legal_TRAIN_ancestry'] or r['source_A'] in hard or r['target_B'] in hard:continue
        else:
            if r['source_token'] in hard:continue
        r.update(eligible=True,legal_TRAIN_ancestry=True,frame_type='SYNTHETIC',ancestor_variant_weight=1.)
        selected.append(r)
        if len(selected)==2:break
    assert len(selected)==2
    return selected,path

def build_one(job):
    global _READY
    domain,row,scope=job
    if not _READY:setup('synthetic_cache/'+domain+'/'+str(os.getpid()),'metric');_READY=True
    import numpy as np
    from synthetic_pickle_compat_v1 import load_frames
    from navsim.common.dataclasses import Scene,SensorConfig
    from navsim.common.enums import SceneFrameType
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
    from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
    from nv2_common import sampling
    raw=Path(row.get('raw_path',row.get('output_pkl')));assert ref(raw)==row['raw']
    assert row['eligible'] and row['legal_TRAIN_ancestry'] and row['frame_type']=='SYNTHETIC'
    token=row['token'];folder=ROOT/'synthetic_cache_v1'/scope/domain/token
    if (folder/'COMPLETE.json').exists():
        d=read(folder/'COMPLETE.json');assert d['raw']==row['raw'];return ref(folder/'COMPLETE.json')
    frames=[dict(f,lidar_path=f.get('lidar_path') or '') for f in load_frames(raw)]
    assert frames[3]['token']==token
    sensor=Path(row.get('sensor_root','/mnt/data/navsim/generator_sensor_blobs'))
    scene=Scene.from_scene_dict_list(frames,sensor,4,len(frames)-4,SensorConfig.build_no_sensors())
    scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],os.environ['NUPLAN_MAP_VERSION'])
    folder.mkdir(parents=True,exist_ok=True)
    processor=MetricCacheProcessor(str(folder/'native_processor_cache'),True,sampling())
    cache=processor.compute_metric_cache(scenario);automatic_type=str(cache.scene_type)
    cache.scene_type=SceneFrameType.SYNTHETIC;cache.human_trajectory=None
    assert len(cache.observation.detections_tracks)==41 and len(cache.future_tracked_objects)==40
    gt=scene.get_future_trajectory(8).poses;assert gt.shape==(8,3) and np.isfinite(gt).all()
    target=folder/'METRIC_SYNTHETIC.pkl.xz';assert not target.exists()
    payload=lzma.compress(pickle.dumps(cache,protocol=pickle.HIGHEST_PROTOCOL),preset=0)
    with target.open('xb') as f:f.write(payload)
    gt_path=folder/'BORROWED_GT.npz';assert not gt_path.exists();np.savez(gt_path,trajectory=gt)
    save(folder/'COMPLETE.json',dict(status='READY_CURRENT_IL_SYNTHETIC_V2_METRIC_INPUT',domain=domain,token=token,
        raw=row['raw'],cache=ref(target),GT_geometry=ref(gt_path),GT_is_not_real_human_exemption_reference=True,
        frame_type='SYNTHETIC',automatic_frame_type_before_metadata_override=automatic_type,
        no_original_only_human_exemption=True,observations=41,future_tracks=40,
        observed_TTC_support_seconds=4.,source_ancestor_variant_weight=row['ancestor_variant_weight'],
        source_row=row,engineering_only=scope=='DSW',no_IL_prediction_or_quality_filter=True,
        processor_source=ref(V2/'navsim/planning/metric_caching/metric_cache_processor.py')))
    return ref(folder/'COMPLETE.json')

def worker(a):
    setup('synthetic_cache_parent/'+a.domain,'metric')
    rows,source=source_rows(a)
    selected=rows[a.shard::a.shards];outputs=[]
    with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for item in pool.map(build_one,[(a.domain,r,a.scope) for r in selected]):
            outputs.append(item);progress(len(outputs),len(selected),'synthetic_official_v2_cache_'+a.domain)
    save(ROOT/'synthetic_cache_v1'/a.scope/a.domain/f'part{a.shard:02d}.json',dict(
        status='COMPLETE_SYNTHETIC_OFFICIAL_CACHE_SHARD',domain=a.domain,shard=a.shard,shards=a.shards,
        eligible_pool=len(rows),scenes=len(selected),records=outputs,eligibility=ref(source)))
    print('SYNTHETIC_OFFICIAL_CACHE_SHARD_READY',a.domain,a.shard,len(outputs),flush=True)

def merge(a):
    setup('synthetic_cache_merge/'+a.domain,'metric');refs=[];records=[]
    for part in range(a.shards):
        p=ROOT/'synthetic_cache_v1'/a.scope/a.domain/f'part{part:02d}.json';d=read(p);refs.append(ref(p));records+=d['records']
    tokens=[]
    for r in records:
        assert ref(r['path'])==r;d=read(r['path']);assert d['frame_type']=='SYNTHETIC' and d['no_original_only_human_exemption'];tokens.append(d['token'])
    assert len(tokens)==len(set(tokens));source_rows_list,source=source_rows(a);assert len(records)==len(source_rows_list)
    save(ROOT/'synthetic_cache_v1'/a.scope/a.domain/'COMPLETE.json',dict(status='READY_ALL_AUTHORIZED_SYNTHETIC_V2_CACHES',
        domain=a.domain,scenes=len(records),records=records,shards=refs,engineering_only=a.scope=='DSW',
        no_quality_or_GT_success_filter=True,source=ref(source)))
    print('SYNTHETIC_METRIC_INPUT_POPULATION_READY',a.domain,len(records),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge']);p.add_argument('--domain',choices=['enterprise','SimScale'],required=True)
    p.add_argument('--scope',choices=['DSW','formal'],default='formal');p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=8);a=p.parse_args();globals()[a.action](a)
