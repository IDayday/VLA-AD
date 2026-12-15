"""Assemble camera conditions and verified trajectory labels for a frozen allocation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from camera import HISTORY_INDICES
from geometry import VIEWS, save_json
from prepare_inputs import TASK, render_identity
from source_spacing import audit_training_exposures, case_spacing


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('selection',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cameras',type=Path,action='append',required=True)
    parser.add_argument('--labels',type=Path,action='append',required=True)
    args=parser.parse_args()
    scenes=json.loads(args.selection.read_text())
    scene_ids={case['sample_id'] for case in scenes}
    if not scenes or len(scene_ids)!=len(scenes) or len({case['token'] for case in scenes})!=len(scenes):
        raise ValueError('Expected unique edit identities and source decisions')
    exceptions=case_spacing(scenes)
    bounds={}
    for key in sorted({key for pair in exceptions for key in pair['sample_ids']}):
        captures=[]
        for camera in VIEWS:
            metadata=TASK/'data/staged'/key/f'{camera}.json'
            times=json.loads(metadata.read_text())['capture_us']
            captures.extend(times[i] for i in HISTORY_INDICES)
        bounds[key]=min(captures),max(captures)
    exceptions=audit_training_exposures(exceptions,bounds)

    cameras={key:{} for key in scene_ids}
    for manifest in args.cameras:
        with manifest.open() as stream:
            for line in stream:
                row=json.loads(line)
                key,view=row['sample_id'].split('--')
                if key not in cameras:
                    continue
                existing=cameras[key].setdefault(view,row)
                if existing!=row:
                    raise ValueError(f'Conflicting calibrated camera inputs for {row["sample_id"]}')

    labels={}
    for manifest in args.labels:
        for row in json.loads(manifest.read_text()):
            key=row['sample_id']
            if key not in scene_ids:
                continue
            if key in labels and (labels[key]['selected'],labels[key]['poses_local'])!=(row['selected'],row['poses_local']):
                raise ValueError(f'Conflicting verified labels for {key}')
            labels[key]=row

    final=[]; gain=[]
    hard=('no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance',
          'traffic_light_compliance','time_to_collision_within_bound')
    for scene in scenes:
        key=scene['sample_id']
        if not cameras[key] or key not in labels:
            raise ValueError(f'Missing calibrated camera inputs or verified labels for {key}')
        proposal=labels[key]
        if render_identity(scene)!=render_identity(proposal) or scene['event']!=proposal['event']:
            raise ValueError(f'Label replay used a different inserted event for {key}')
        original=scene['selected']; revised=proposal['selected']
        added_progress=revised['progress_m']-original['progress_m']
        if (added_progress>=1. and revised['native_metrics']['pdm_score']+1e-8>=original['native_metrics']['pdm_score']):
            scene=dict(scene,selected=revised,poses_local=proposal['poses_local'])
            gain.append(added_progress)
        if len(scene['poses_local'])!=65 or any(scene['selected']['native_metrics'][name]!=1. for name in hard):
            raise ValueError(f'Invalid full-horizon or native-safe supervision for {key}')
        final.append(scene)

    root=args.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    order=[item for scene in scenes for item in cameras[scene['sample_id']].values()]
    pending=root/'camera-edits.tmp'
    pending.write_text(''.join(json.dumps(row)+'\n' for row in order))
    pending.replace(root/'camera-edits.jsonl')
    save_json(root/'scenes-for-training.json',final)
    save_json(root/'source-spacing.json',exceptions)
    save_json(root/'preflight.json',dict(status='PASS',scenes=len(final),conditions=len(order),
              by_category=Counter(r['event']['kind'] for r in final),sources=Counter(r['origin'] for r in final),
              cities=Counter(r['map'] for r in final),pairs_under_4s=len(exceptions),trajectory_updates=len(gain),
              median_progress_gain_m=round(median(gain),3) if gain else None,dlc_submitted=False))
    print(f'PREFLIGHT {len(final)} scenes, {len(order)} camera conditions, {len(gain)} updated trajectories',flush=True)


if __name__=='__main__':
    main()
