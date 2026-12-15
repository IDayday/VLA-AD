"""Search scored-category hosts and record why individual scene edits were rejected."""

import argparse
from hashlib import sha256
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import islice, zip_longest
import json
from pathlib import Path
import random

import numpy as np

import camera
import geometry
from event_motion import actor_pose, shows_approach
from geometry import Scene, save_json
from plan_expert import choose
from prepare_inputs import recorded_projections, visible_exposures
from raw_sources import source_paths
from recorded_route import straight_roadblock
from source_spacing import BACKFILL_GAP_US, CROSS_CATEGORY_GAP_US, SAME_CATEGORY_GAP_US
from templates import EVENT_REVISIONS, Host, host_matches, make_event


TASK=Path(__file__).resolve().parents[1]


def diverse_order(rows, category, seed, windows_per_log):
    groups=defaultdict(list)
    rng=random.Random(f'{seed}-{category}')
    for row in rows:
        if host_matches(row,category):
            groups[row['map'],row['session'],row['log']].append(row)
    for group in groups.values():
        rng.shuffle(group)
    by_city=defaultdict(list)
    for key in sorted(groups):
        by_city[key[0]].append(key)
    for keys in by_city.values():
        rng.shuffle(keys)
    order=[key for batch in zip_longest(*by_city.values()) for key in batch if key is not None]
    for start in range(0,max(map(len,groups.values()),default=0),windows_per_log):
        for key in order:
            yield from groups[key][start:start+windows_per_log]


def plan_offer(host,row,category,generator,variants,*,retry_stops=None):
    reason='road_semantics'
    for _ in range(variants):
        offer=make_event(host,row,category,generator)
        if offer is None:
            break
        event,actors=offer
        if not shows_approach(category,actors):
            reason='cross_traffic_starts_after_training_exposures'
            continue
        case,reason=choose(host,event,actors)
        if case is not None:
            return case,None
        if retry_stops is not None and reason=='no_safe_6p4s_plan' and event['choice']=='brake':
            retry_stops.append((event,actors))
    return None,reason


def adaptive_offer(host, row, category, generator, variants, attempts, stats):
    # Always measure the legacy search first on exactly the same host.
    retry_stops = []
    case, reason = plan_offer(host, row, category, generator, variants, retry_stops=retry_stops)
    stats['baseline_pass' if case else 'baseline_' + reason] += 1
    if case is not None:
        return case, None
    for event, actors in retry_stops:
        case, reason = choose(host,event,actors,extra_stops=True)
        if case is not None:
            stats['rescued'] += 1
            stats['same_layout_improved_stop'] += 1
            case['alternative'] = 0
            return case, None
    for alternative in range(1, attempts + 1):
        offer = make_event(host, row, category, generator, alternative=alternative)
        if offer is None:
            continue
        event, actors = offer
        if not shows_approach(category, actors):
            continue
        case, reason = choose(host, event, actors, extra_stops=True)
        if case is None and reason == 'no_safe_6p4s_plan':
            case, reason = choose(host, event, actors)
        if case is not None:
            stats['rescued'] += 1
            case['alternative'] = alternative
            return case, None
    return None, reason


def ranked_windows(rows):
    # Keep the priority band while batching adjacent reads of the same log.
    for start in range(0, len(rows), 1024):
        yield from sorted(rows[start:start+1024],key=lambda row:(row['map'],row['log'],row['index']))


def scan(task):
    category,rows,quota,attempts,seed,out,retime,recover_route,alternatives,ranked=task
    generator=np.random.default_rng(np.random.SeedSequence([seed,*category.encode()]))
    variants=6 if category=='C-2' else (3 if category in {'V-2','V-10','V-11','C-10'} else 1)
    windows_per_log=48 if quota>=200 else 18
    options=dict(seed=seed,source_rows=len(rows),quota=quota,attempts=attempts,
                 event_revision=EVENT_REVISIONS.get(category,1),event_variants=variants,
                 windows_per_log=windows_per_log,retime=retime)
    if recover_route:
        options['recover_straight_route']=True
    if alternatives or ranked:
        options.update(alternatives=alternatives,ranked=ranked,
                       source_digest=sha256(' '.join(row['token'] for row in rows).encode()).hexdigest())
    if retime:
        from retime_cross_traffic import plan_retimed_cross_traffic
    finished=out/f'{category}-summary.json'
    partial=out/f'{category}-checkpoint.json'
    if finished.exists():
        result=json.loads(finished.read_text())
        if result.get('options')==options and (out/f'{category}.json').exists():
            return result
    paths=source_paths()
    camera.actor_pose=actor_pose
    geometry.road_map=lru_cache(maxsize=4)(geometry.road_map.__wrapped__)
    good=[]; rejects=Counter(); selected_times=defaultdict(list)
    city=Counter(); examined=0
    comparison=Counter()
    if partial.exists():
        snapshot=json.loads(partial.read_text())
        if snapshot['options']!=options:
            raise ValueError(f'{category} resume parameters differ from the original search')
        good=snapshot['candidates']; rejects.update(snapshot['rejected']); examined=snapshot['examined']
        generator.bit_generator.state=snapshot['rng']
        comparison.update(snapshot.get('comparison', {}))
        for case in good:
            selected_times[case['session']].append(case['t0_us'])
            city[case['map']]+=1

    def checkpoint():
        save_json(partial,dict(options=options,candidates=good,rejected=rejects,examined=examined,
                               comparison=comparison,rng=generator.bit_generator.state))

    order=ranked_windows(rows) if ranked else diverse_order(rows,category,seed,windows_per_log)
    for row in islice(order,examined,attempts):
        if len(good)>=quota:
            break
        if examined and examined%(500 if alternatives else 2500)==0:
            checkpoint()
        examined+=1
        if any(abs(row['t0_us']-t)<7_000_000 for t in selected_times[row['session']]):
            rejects['same_event_time_near_duplicate']+=1
            continue
        try:
            scene=Scene(row['log'],row['index'])
            inferred_roadblock=None
            if not scene.origin.get('roadblock_ids'):
                if recover_route and row['origin']=='nuplan_train_raw':
                    inferred_roadblock=straight_roadblock(scene)
                if inferred_roadblock is None:
                    rejects['source_route_missing']+=1
                    continue
            host=Host(scene)
            if retime:
                case,reason=plan_retimed_cross_traffic(host,generator)
            elif alternatives:
                case,reason=adaptive_offer(host,row,category,generator,variants,alternatives,comparison)
            else:
                case,reason=plan_offer(host,row,category,generator,variants)
            if case is None:
                rejects[reason]+=1
                continue
            views=camera.camera_windows(scene,paths)
            projection=camera.regions_for_case(scene,views,case['actors'])
        except (OSError,ValueError,IndexError,LookupError) as error:
            rejects[f'input_{type(error).__name__}']+=1
            continue
        areas={cam: (np.asarray(b)[:,:,2:] - np.asarray(b)[:,:,:2]).prod(axis=-1)[...,list(camera.HISTORY_INDICES)]
               for cam,b in projection.items()}
        if retime:
            original=recorded_projections(scene,views,case['actors'])
            original_areas={cam:(np.asarray(b)[:,:,2:]-np.asarray(b)[:,:,:2]).prod(axis=-1)[...,list(camera.HISTORY_INDICES)]
                            for cam,b in original.items()}
            if any(np.sum((arr>=160)&(areas[cam]<160))>1 for cam,arr in original_areas.items()):
                rejects['replacement_exits_camera_too_early']+=1
                continue
        observable=np.stack(list(areas.values()))>=160
        if not observable.any(axis=(0,2)).all() or not observable.any():
            rejects['insufficient_actor_visibility']+=1
            continue
        if not (observable.sum(axis=(0,2))>=2).all():
            rejects['only_one_visible_training_exposure']+=1
            continue
        max_overlap=.35 if category=='C-4' and alternatives else .60
        if np.any(visible_exposures(projection,max_overlap=max_overlap)<2):
            rejects['overlapping_projection_hides_an_actor']+=1
            continue
        revision=case['event'].get('template_revision')
        sample_id=f'{category}-{row["token"]}'
        if revision is not None:
            sample_id+=f'r{revision}'
        if case['event'].get('observed_phase'):
            sample_id+='p2'
        if case['event']['road_feature']=='pedestrian_crossing_from_unmarked_road_edge':
            sample_id+='unmarked'
        if case['event'].get('yield_subtype')=='mapped_stop_or_yield':
            sample_id+='stop'
        if case['event']['road_feature']=='turning_conflict_on_junction_connector':
            sample_id+='junction'
        if case['event']['road_feature']=='unsafe_merge_from_adjacent_lane':
            sample_id+='adjacent'
        if case['event']['road_feature'] in {'two_vehicle_aftermath','two_vehicle_chain_obstruction'}:
            sample_id+='aftermath' if case['event']['road_feature']=='two_vehicle_aftermath' else 'chain'
        if case['event']['road_feature']=='obstruction_with_recorded_vehicle':
            sample_id+='recorded'
        if retime:
            sample_id+='retimed'
        if inferred_roadblock is not None:
            sample_id+='maproute'
            case['inferred_roadblock']=inferred_roadblock
        if alternatives:
            signature=sha256(json.dumps(case['actors'],sort_keys=True).encode()).hexdigest()[:10]
            sample_id+=f'a{signature}'
            comparison['visible_rescued' if 'alternative' in case else 'visible_baseline']+=1
        good.append(dict(case,**row,sample_id=sample_id,
                         proposed_render_views=[cam for cam,b in projection.items() if np.any(b)],
                         city_training_visibility={cam:int(np.sum(a>=160)) for cam,a in areas.items()}))
        city[row['map']]+=1
        selected_times[row['session']].append(row['t0_us'])
        if len(good)%10==0:
            print(category, len(good), examined, dict(rejects), flush=True)
        if len(good)%50==0:
            checkpoint()
    summary=dict(status='PREPARED',category=category,candidates=len(good),examined=examined,
                 by_city=dict(city),rejected=rejects,options=options,comparison=comparison)
    save_json(out/f'{category}.json',good)
    save_json(finished,summary)
    print(summary,flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--category',action='append')
    parser.add_argument('--quota',type=int,default=420)
    parser.add_argument('--attempts',type=int,default=58859)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--seed',type=int,default=1212)
    parser.add_argument('--source',type=Path,action='append',help='one or more source window indexes')
    parser.add_argument('--exclude-reserved',type=Path,action='append',default=[])
    parser.add_argument('--allow-close-cross-category',action='store_true',
                        help='search deficit windows at least 2 seconds from reserved decisions in other categories')
    parser.add_argument('--recover-straight-route',action='store_true',
                        help='check raw nuPlan windows with a uniquely matched recorded roadblock')
    parser.add_argument('--retime-cross-traffic',action='store_true')
    parser.add_argument('--alternatives',type=int,default=0,help='additional placements after the original proposal fails')
    parser.add_argument('--ranked',action='store_true',help='read category-specific context priority from deficit_windows')
    parser.add_argument('--start',type=int,default=0,help='skip this many rows of the ranked source')
    parser.add_argument('--out',type=Path,default=TASK/'work/candidates')
    args=parser.parse_args()
    ranking=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())['ranking']
    allowed=[row['category'] for row in ranking if row['planned_samples']]
    categories=args.category or allowed
    if set(categories)-{r['category'] for r in ranking} or len(set(categories))!=len(categories):
        raise ValueError('Expected distinct categories from the scored event list')
    if args.retime_cross_traffic and categories!=['C-2']:
        raise ValueError('Recorded cross-traffic retiming is implemented for C-2')
    if args.alternatives < 0 or (args.alternatives and args.retime_cross_traffic):
        raise ValueError('Alternative placement search requires a nonnegative budget and inserted actors')
    if args.ranked and (len(categories)!=1 or not args.source):
        raise ValueError('Ranked windows need a single category and its source')
    if args.start < 0 or args.start and (not args.ranked or len(args.source)!=1):
        raise ValueError('A starting offset requires one ranked source')
    source={}
    for index in args.source or [TASK/'inputs/source-windows.jsonl']:
        with index.open() as stream:
            end = args.start + args.attempts if args.ranked and not args.exclude_reserved else None
            lines = islice(stream,args.start,end) if args.ranked else stream
            for line in lines:
                row=json.loads(line)
                source.setdefault(row['token'],row)
    source=list(source.values())
    reserved=defaultdict(list)
    for path in args.exclude_reserved:
        for case in json.loads(path.read_text()):
            reserved[case['session']].append((case['event']['kind'],case['t0_us']))
    cross_gap=BACKFILL_GAP_US if args.allow_close_cross_category else CROSS_CATEGORY_GAP_US

    def eligible(category):
        if not reserved:
            return source
        return [row for row in source if all(
            abs(row['t0_us']-t)>=(SAME_CATEGORY_GAP_US if kind==category else cross_gap)
            for kind,t in reserved.get(row['session'],()))]

    jobs=[(category,eligible(category),args.quota,args.attempts,args.seed,args.out,args.retime_cross_traffic,
           args.recover_straight_route,args.alternatives,args.ranked)
          for category in categories]
    if args.workers==1:
        summary=list(map(scan,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            summary=list(pool.map(scan,jobs))
    save_json(args.out/'summary.json',summary)


if __name__=='__main__':
    main()
