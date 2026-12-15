"""Enterprise pool ancestry and observed support; not model/score qualification."""
from s215_common_v1 import *
import argparse,collections,concurrent.futures,csv,io,pickle

class CompatibleUnpickler(pickle.Unpickler):
    def find_class(self,module,name):return super().find_class(module.replace('numpy._core','numpy.core'),name)

def inspect(row,by_token,held_sessions):
    import numpy as np
    p=Path(row['output_pkl']);frames=CompatibleUnpickler(io.BytesIO(p.read_bytes())).load()
    assert isinstance(frames,list) and len(frames)>=4
    current=frames[3];meta=current.get('synthetic_transfer',{});a=meta.get('source_token');b=meta.get('target_token')
    parents=[by_token.get(t) for t in [a,b]];reasons=[]
    for label,token,parent in zip(['source_A','target_B'],[a,b],parents):
        if parent is None:reasons.append(label+'_unproven_TRAIN_origin')
        elif parent['population']!='TRAIN':reasons.append(label+'_'+parent['population'])
        elif parent['session'] in held_sessions:reasons.append(label+'_held_session_overlap')
    times=np.array([f['timestamp'] for f in frames],float)/1e6
    monotonic=bool(np.all(np.diff(times)>0));history=float(times[3]-times[0]);future=float(times[-1]-times[3])
    images=[Path('/mnt/data/navsim/generator_sensor_blobs')/f['cams']['CAM_F0']['data_path'] for f in frames[:4]]
    missing_images=[str(p) for p in images if not p.is_file()]
    finite_ego=all(np.isfinite(np.asarray(f['ego2global_translation'],float)).all() and
                   np.isfinite(np.asarray(f['ego2global_rotation'],float)).all() for f in frames)
    support=dict(history_seconds=history,future_seconds=future,frames=len(frames),
        monotonic_timestamps=monotonic,finite_ego=bool(finite_ego),
        all_frame_annotations=all(isinstance(f.get('anns'),dict) for f in frames),
        valid_front_images=not missing_images,
        nominal_official_history_1_5s=history>=1.49,
        nominal_official_future_5s=future>=4.99,
        roadblock_ids_present=bool(current.get('roadblock_ids')),
        map_location=current.get('map_location'))
    plausible=all(support[k] for k in ['monotonic_timestamps','finite_ego','all_frame_annotations',
        'valid_front_images','nominal_official_history_1_5s','nominal_official_future_5s','roadblock_ids_present'])
    return dict(clip_id=row['clip_id'],token=current['token'],output_pkl=str(p),
        raw=ref(p),source_A=a,target_B=b,parent_populations=[x['population'] if x else None for x in parents],
        parent_sessions=[x['session'] if x else None for x in parents],
        ancestry_group=str(a)+'|'+str(b),legal_TRAIN_ancestry=not reasons,exclusion_reasons=reasons,
        observable_support=support,plausible_full_v2_support=bool(plausible),
        valid_front_image_paths=list(map(str,images)),missing_images=missing_images,
        no_prediction_or_quality_filter=True,not_yet_a_metric_cache_or_PDMS_qualification=True)

def main(a):
    setup('s216_audit/'+a.scope,'metric');data=read(NV/'resources/DATA.json');by_token={};held=set()
    for pop,ids in data['indices'].items():
        if pop not in ['TRAIN','TUNE','TEST']:continue
        for i in ids:
            row=data['rows'][i];by_token[row['token']]=dict(population=pop,session=row['session'])
            if pop!='TRAIN':held.add(row['session'])
    manifest=Path('/mnt/data/navsim/generator_navsim_logs_manifest.csv')
    with manifest.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==3613 and len({r['output_pkl'] for r in rows})==3613
    if a.scope=='DSW':rows=rows[:8]
    records=[]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        for j,d in enumerate(pool.map(lambda r:inspect(r,by_token,held),rows)):
            records.append(d)
            if (j+1)%64==0:progress(j+1,len(rows),'S216_ancestry_and_observation_audit')
    groups=collections.Counter(d['ancestry_group'] for d in records if d['legal_TRAIN_ancestry'] and d['plausible_full_v2_support'])
    for d in records:d['ancestor_variant_weight']=1/groups[d['ancestry_group']] if d['ancestry_group'] in groups else 0.
    excluded=collections.Counter(reason for d in records for reason in d['exclusion_reasons'])
    out=ROOT/'S216_targeted_build/audit'/a.scope
    save(out/'COMPLETE.json',dict(status='READY_S216_ENTERPRISE_ANCESTRY_AND_OBSERVATION_AUDIT',
        scope=a.scope,total_pool=3613,audited=len(records),engineering_only=a.scope=='DSW',
        legal_TRAIN=sum(d['legal_TRAIN_ancestry'] for d in records),exclusions=dict(excluded),
        nominal_v2_supported=sum(d['plausible_full_v2_support'] for d in records),
        eligible_for_actual_v2_cache_gate=sum(d['legal_TRAIN_ancestry'] and d['plausible_full_v2_support'] for d in records),
        eligible_ancestry_pairs=len(groups),records=records,manifest=ref(manifest),
        official_observation_requirement_source=ref(V2/'navsim/planning/metric_caching/metric_cache_processor.py'),
        cache_scoring_and_current_IL_prediction_still_required=True,
        no_unsupported_TTC_or_history_filled_safe=True,no_shared_asset_modified=True))
    print('S216_SOURCE_SUPPORT_AUDIT_DONE',a.scope,len(records),dict(excluded),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['DSW','formal'],default='DSW');p.add_argument('--workers',type=int,default=8);main(p.parse_args())
