"""CPU-only physical labels and baseline diagnostics for the fixed paired cohort."""
import argparse
import concurrent.futures as cf
import json
import pickle
import time
import traceback
from pathlib import Path

from qualify_geometry import context, score
from score_recovery import score_pool
import numpy as np
import torch

HEADS = ['no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound',
         'ego_progress','driving_direction_compliance','history_comfort']
SAFETY = ['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
          'traffic_light_compliance','time_to_collision_within_bound']

def atomic_json(path, value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.rename(path)

def label_one(job):
    record, row, output = job
    start = time.monotonic()
    key = record['key']
    output = Path(output)
    try:
        synthetic = record['source_kind']=='recovery'
        assert record['scene_id']==row['scene_id'] and record['parent_session']==row['parent_session']
        assert record['research_split']==row['research_split']
        assert row['max_absolute_timestamp_difference_us']<=50000
        expected = row['token'] if synthetic else row['nominal_token']
        assert record['token']==expected
        source = row if synthetic else {'current_index':row['nominal_current_index'], 'log_path':row['nominal_log_path']}
        cache, teacher = context(source,synthetic)
        data = torch.load(record['path'],map_location='cpu',weights_only=False)
        assert data['token']==expected and data['source_kind']==record['source_kind']
        proposals = data['proposals'][0].float().numpy()
        selected = data['selected'][0].float().numpy()
        assert proposals.shape==(64,8,3) and selected.shape==teacher.shape==(8,3)
        pool = np.concatenate([proposals,selected[None],teacher[None],np.zeros_like(teacher)[None]],axis=0)
        replay = score_pool(cache,pool)
        reactive = score(cache,selected,True)
        labels = np.array([[m[h] for h in HEADS] for m in replay[:64]],dtype=np.float32)
        assert labels.shape==(64,6) and np.isfinite(labels).all() and (labels>=0).all() and (labels<=1).all()
        feasible = np.array([all(m[h]>=1-1e-8 for h in SAFETY) and m['ego_progress']>=0.5 for m in replay])
        initial_box=cache.ego_state.car_footprint.oriented_box.geometry
        overlaps=[a.track_token for a in cache.current_tracked_objects[0].tracked_objects.tracked_objects
                  if a.box.geometry.intersects(initial_box)]
        context_path=output/(key+'_context.pkl')
        temporary=context_path.with_name(context_path.name+'.tmp')
        with temporary.open('wb') as file:
            pickle.dump(cache,file)
        temporary.rename(context_path)
        label_path=output/(key+'_labels.npz')
        temporary=label_path.with_name(label_path.name+'.tmp')
        with temporary.open('wb') as file:
            np.savez_compressed(file,teacher=teacher,labels=labels,head_metrics=np.array(HEADS))
        temporary.rename(label_path)
        result=dict(record,status='passed',label_path=str(output/(key+'_labels.npz')),
                    context_path=str(output/(key+'_context.pkl')),raw_replay_metrics=replay,
                    native_selected_reactive_metrics=reactive,initial_overlap_track_tokens=overlaps,
                    teacher_passes_raw_safety=not overlaps and all(replay[65][h]>=1-1e-8 for h in SAFETY),
                    feasible_native_candidates=int(feasible[:64].sum()),native_blend_feasible=bool(feasible[64]),
                    best_single_candidate_score=max(m['pdm_score'] for m in replay[:64]),
                    best_candidate_or_native_blend_score=max(m['pdm_score'] for m in replay[:65]),
                    native_blend_replay_score=replay[64]['pdm_score'],teacher_replay_score=replay[65]['pdm_score'],
                    stationary_target_feasible=bool(feasible[66]),seconds=time.monotonic()-start,
                    label_mapping={'comfort':'history_comfort'},human_penalty_filter=False,
                    scope='TRAIN_one_frame_v2_components_not_official_two_stage_EPDMS')
    except Exception:
        result=dict(record,status='failed',traceback=traceback.format_exc(),seconds=time.monotonic()-start)
    atomic_json(output/(key+'.json'),result)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--cache-summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--max-records',type=int,default=0)
    parser.add_argument('--scope',choices=['full','dev','smoke'],default='full')
    args=parser.parse_args()
    assert 1<=args.workers<=16
    torch.set_num_threads(1)
    cohort=json.loads(args.cohort.read_text())
    assert cohort['cohort_rows']==489
    rows={r['scene_id']:r for r in cohort['rows']}
    summary=json.loads(args.cache_summary.read_text())
    assert summary['status']=='passed'
    records=summary['records'][:args.max_records or None]
    assert len({x['key'] for x in records})==len(records)
    expected={sid+'_'+kind for sid in rows for kind in ['nominal','recovery']}
    actual={x['key'] for x in records}
    assert actual<=expected
    complete=actual==expected
    if args.scope=='full':
        assert not args.max_records and complete and len(records)==978, 'Full label stage requires every fixed cohort pair'
        assert sum(x['research_split']=='dev' for x in records)==180
    elif args.scope=='dev':
        expected_dev={sid+'_'+kind for sid,row in rows.items() if row['research_split']=='dev'
                      for kind in ['nominal','recovery']}
        assert not args.max_records and actual==expected_dev and len(records)==180
        assert all(x['research_split']=='dev' for x in records)
    else:
        assert 0<len(records)<=4, 'Smoke is limited to four records'
    args.output.mkdir(parents=True,exist_ok=False)
    jobs=[(x,rows[x['scene_id']],str(args.output)) for x in records]
    start=time.monotonic()
    results=[]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(label_one,jobs):
            results.append(result)
            if len(results)<=4 or len(results)%20==0:
                print(json.dumps({'completed':len(results),'expected':len(records),'key':result['key'],
                                  'status':result['status'],'seconds':result['seconds']}),flush=True)
    failures=[x['key'] for x in results if x['status']!='passed']
    pairs={}
    for result in results:
        if result['status']=='passed':
            pairs.setdefault(result['scene_id'],{})[result['source_kind']]=result
    # Apply a predeclared data-quality rule only to TRAIN supervision, never
    # remove difficult DEV outcomes. Both arms use exactly the same valid pairs.
    train_pairs=[sid for sid,pair in pairs.items() if set(pair)=={'nominal','recovery'}
                 and pair['nominal']['research_split']=='train'
                 and all(x['teacher_passes_raw_safety'] for x in pair.values())]
    compact=[{k:v for k,v in x.items() if k!='raw_replay_metrics'} for x in results]
    report={'status':'passed' if not failures else 'failed','records':compact,'failures':failures,
            'coverage_scope':args.scope,'complete_scope':True,'complete_cohort':complete,'expected_cohort_records':len(expected),
            'requested_records':len(records),'qualified_train_pair_ids':sorted(train_pairs),
            'train_supervision_rule':'Both teachers pass all five raw safety metrics and neither initial ego overlaps an actor; whole paired TRAIN example retained or excluded. DEV remains complete.',
            'head_metric_order':HEADS,'source_cohort':str(args.cohort),'source_cache':str(args.cache_summary),
            'scope':'one_frame_v2_components_not_official_two_stage_EPDMS',
            'gpu_hours':0,'test_data_used':False,'wall_seconds':time.monotonic()-start}
    atomic_json(args.output/'summary.json',report)
    if failures:
        raise RuntimeError(f'{len(failures)} geometry jobs failed; read per-item tracebacks, no partial aggregate')
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','qualified_train_pair_ids']}),flush=True)

if __name__=='__main__':
    main()
