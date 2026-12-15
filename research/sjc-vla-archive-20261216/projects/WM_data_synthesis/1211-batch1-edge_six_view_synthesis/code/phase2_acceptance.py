"""Validate matched closed-loop runs after video decoding and visual inspection."""

import argparse
import ast
import json
from pathlib import Path
import re

import numpy as np


TASK=Path(__file__).resolve().parents[1]
DATA=TASK/'data/phase2-nurec'
MODES=('early_brake','late_brake','edge')


def read(path):
    return json.loads(path.read_text())


def native_metrics(log):
    rows={}
    pattern=re.compile(r'Aggregated metrics for ([-a-f0-9]+): (\{.*\})')
    for line in log.read_text().splitlines():
        m=pattern.search(line)
        if m:
            rows[m[1]]=ast.literal_eval(m[2])
    return rows


def fixed_action_comparison(early,late):
    e=np.asarray(early['ego_aabb_center_world'],dtype=float)
    l=np.asarray(late['ego_aabb_center_world'],dtype=float)
    times=np.intersect1d(e[:,0],l[:,0])
    start=max(early['handover_us'],late['handover_us'])
    times=times[times>=start]
    if len(times)<5:
        raise ValueError('The two policies lack matching controlled timestamps')
    local=[np.column_stack([np.interp(times,a[:,0],values) for values in a[:,1:4].T]) for a in (e,l)]
    window=(times>=start+1_000_000)&(times<=start+2_500_000)
    if sum(window)<5:
        raise ValueError('The fixed action pair lacks a shared post-handover interval')
    duration=float(np.ptp(times[window]))/1e6
    speeds=[float(np.linalg.norm(np.diff(poses[window],axis=0),axis=1).sum()/duration) for poses in local]
    return dict(max_displacement_m=float(np.max(np.linalg.norm(local[0]-local[1],axis=1))),
                early_mean_speed_mps=speeds[0],late_mean_speed_mps=speeds[1])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_root',type=Path)
    args=parser.parse_args()
    root=args.run_root.resolve()
    cases=[]
    visual=read(TASK/'records/phase2-visual-review.json')
    for row in read(DATA/'scenes.json'):
        kind=row['category']
        spot=DATA/kind
        run=root/kind
        runs=read(run/'rollouts.json')
        decoded=read(spot/'replays/summary.json')
        native=native_metrics(root/f'{kind}.log')
        if set(runs)!=set(MODES) or set(decoded)!=set(MODES) or len(native)!=3:
            raise ValueError(f'Incomplete closed-loop modes for {kind}')
        if visual['cases'][kind]['status']!='PASS' or not (run/'matched-original-edited.jpg').is_file():
            raise ValueError(f'Missing visual acceptance for {kind}')
        trajectories={}
        inserts={actor['id'] for actor in read(spot/'scene.json')['actors']}
        for mode in MODES:
            result=decoded[mode]
            if (len(result['frames'])!=6 or min(result['frames'].values())<20 or result['plans']<5
                    or result['max_render_pose_error_m']>.10 or result['inconsistent_gait_ticks']!=0):
                raise ValueError(f'RGB, geometry or phase validation failed in {kind} {mode}')
            requests=result['actor_registered_in_camera_requests']
            if set(requests)!=set(result['frames']) or any(
                    set(counts)!=inserts or min(counts.values())<1 for counts in requests.values()):
                raise ValueError(f'An inserted actor has no native render requests in {kind} {mode}')
            by_actor={actor:[] for actor in inserts}
            for point in result['actors_and_clearance']:
                by_actor[point['track_id']].append(point)
            target_metrics={actor:dict(minimum_distance_m=min(x['distance_m'] for x in points),
                contact_steps=sum(x['collision'] for x in points)) for actor,points in sorted(by_actor.items())}
            source=Path(runs[mode]['directory'])
            metric=native[runs[mode]['rollout_uuid']]
            trajectories[mode]=dict(run=str(source),driver_plans=result['plans'],frames=result['frames'],
                target_gap_m=result['minimum_distance_m'], target_collision_steps=result['collision_steps'],
                inserted_actor_metrics=target_metrics,
                native_collision_any=float(metric['collision_any']), native_metrics=metric,
                max_render_pose_error_m=result['max_render_pose_error_m'],
                inconsistent_gait_ticks=result['inconsistent_gait_ticks'])
        fixed=fixed_action_comparison(decoded['early_brake'],decoded['late_brake'])
        if fixed['max_displacement_m']<.1 or fixed['late_mean_speed_mps']-fixed['early_mean_speed_mps']<.5:
            raise ValueError(f'Earlier braking did not slow the actual vehicle measurably in {kind}')
        cases.append(dict(category=kind, clip_id=row['clip_id'],uuid=row['uuid'],
                          max_matched_displacement_m=fixed['max_displacement_m'], fixed_action=fixed,
                          modes=trajectories,
                          matched_comparison=str(run/'matched-original-edited.jpg')))
    result=dict(status='PASS',suite='eval875-derived edit and closed-loop verification',n_rollouts=9,
                run_root=str(root),cases=cases)
    (TASK/'records/phase2-acceptance.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
