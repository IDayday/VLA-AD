"""Validate delivery to GA2 and score all complete autonomous sessions with the team evaluator."""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[2]
RUN = TASK / 'work/phase3-ga2'
DATA = TASK / 'data/phase3-ga2'
TEAM = Path('/mnt/data/alpasim/0.197.0-ppu22')
sys.path[:0] = [str(TASK / 'code'), str(TEAM / '1121-first-baselines/code'), str(TEAM / 'config/nurec-ppu')]
from aggregate_campaign import aggregate
from alpasim_utils.logs import async_read_pb_log
from phase2_review import SLOTS, export, footprint
from phase2_acceptance import native_metrics


def read(path):
    return json.loads(path.read_text())


async def contact_details(path, handover, destination):
    import polars as pl

    overlaps = defaultdict(list)
    async for event in async_read_pb_log(str(path/'rollout.asl'), raise_on_malformed=True):
        field = event.WhichOneof('log_entry')
        if field == 'rollout_metadata':
            boxes = {a.actor_id:a.aabb for a in event.rollout_metadata.actor_definitions.actor_aabb}
        elif field == 'actor_poses' and event.actor_poses.timestamp_us >= handover:
            actors = {a.actor_id:a.actor_pose for a in event.actor_poses.actor_poses}
            ego = footprint(actors['EGO'], boxes['EGO'])
            for key, pose in actors.items():
                if key != 'EGO' and key in boxes and ego.intersects(footprint(pose, boxes[key])):
                    overlaps[key].append((event.actor_poses.timestamp_us - handover) / 1e6)
    metrics = pl.read_parquet(path/'metrics.parquet')
    hits = metrics.filter(pl.col('name').str.starts_with('collision_') &
                          (pl.col('values') > 0) & pl.col('valid')).select('name','timestamps_us')
    details = dict(takeover_us=handover, box_intersections_s=overlaps, native_contacts=hits.to_dicts())
    destination.write_text(json.dumps(details, indent=2)+'\n')


async def verify_asl(directory, uuid, scene):
    rendered = defaultdict(list)
    changes = []
    for line in (directory / 'renderer.log').read_text().splitlines():
        if line.startswith('PROCESSED '):
            _, camera, number, timestamp, change = line.split()
            assert len(rendered[camera]) == int(number) and 0 < float(change) < 1
            rendered[camera].append(int(timestamp))
            changes.append(float(change))
    assert set(rendered) == set(SLOTS) and len(changes) == 558
    captures = defaultdict(list)
    plans = 0
    session = seed = None
    path = Path(read(directory / 'rollouts.json')['edge']['directory'])
    async for event in async_read_pb_log(str(path / 'rollout.asl'), raise_on_malformed=True):
        field = event.WhichOneof('log_entry')
        if field == 'rollout_metadata':
            session = event.rollout_metadata.session_metadata
            assert session.session_uuid == uuid and session.scene.source.clip.clip_id == scene['clip_id']
            assert session.n_sim_steps == 92 and session.control_timestep_us == 100000
            assert session.render_start_timestamp_us + event.rollout_metadata.force_gt_duration == scene['takeover_us']
        elif field == 'driver_session_request':
            seed = event.driver_session_request.random_seed
        elif field == 'driver_camera_image':
            image = event.driver_camera_image.camera_image
            assert image.image_bytes
            captures[image.logical_id].append(image.frame_end_us)
        elif field == 'driver_return':
            response = event.driver_return
            # AlpaSim prepends the observed pose to the forty future waypoints.
            poses = response.trajectory.poses
            assert not response.terminate_session and len(poses) == 41
            assert all(b.timestamp_us - a.timestamp_us == 100000 for a,b in zip(poses,poses[1:]))
            plans += 1
    assert session and seed == 20261122 and plans == 70
    expected = [scene['takeover_us'] + i * 100000 for i in range(-22, 71)]
    for camera in SLOTS:
        assert sorted(captures[camera]) == sorted(rendered[camera]) == expected, camera
    return dict(termination='simulation_end', steps=session.n_sim_steps, decisions=plans, seed=seed,
                processed=len(changes), mean_abs_rgb_delta=sum(changes)/len(changes),
                min_abs_rgb_delta=min(changes), frames_per_camera=len(expected))


async def check(kind):
    case = read(TASK / f'data/phase2-nurec/{kind}/scene.json')
    directory = RUN / kind
    run = read(directory / 'rollouts.json')['edge']
    uuid = run['rollout_uuid']
    log = (RUN / f'{kind}.log').read_text()
    assert 'Simulation ended via SimulationEndEvent' in log
    assert 'Session COMPLETED: uuid=' + uuid in log
    driver_log = (directory / 'driver.log').read_text()
    assert uuid in driver_log
    policy = read(directory / 'ga2.json')
    assert (policy['group'],policy['epoch']) == ('g2v2',9)
    trace = await verify_asl(directory, uuid, case)
    await export(case, directory, DATA / kind)
    review = read(DATA / kind / 'summary.json')['edge']
    assert review['max_render_pose_error_m'] < 0.1 and review['inconsistent_gait_ticks'] == 0
    assert all(count == 93 for count in review['frames'].values())
    assert all(min(counts.values()) > 0 for counts in review['actor_registered_in_camera_requests'].values())
    native = native_metrics(RUN / f'{kind}.log')[uuid]
    if float(native['collision_any']):
        await contact_details(Path(run['directory']), case['takeover_us'], directory/'background-contacts.json')
    contact = [round((p['timestamp_us']-review['handover_us'])/1e6,2)
               for p in review['actors_and_clearance'] if p['collision']]
    result = dict(status='PASS', category=kind, policy=policy, uuid=uuid, trace=trace,
                  native=native, target_gap_m=review['minimum_distance_m'],
                  contact_steps=review['collision_steps'], first_contact_s=min(contact, default=None),
                  max_pose_error_m=review['max_render_pose_error_m'], gait_mismatches=review['inconsistent_gait_ticks'])
    (DATA / kind / 'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(kind, trace, result['target_gap_m'], result['contact_steps'], flush=True)


def score():
    groups = [('GA2', RUN, 20261122), ('Edge', TASK / 'work/phase2-nurec/dlc-validated', 20261121)]
    output = {}
    for label, root, seed in groups:
        rows = []
        for scene in read(TASK / 'data/phase2-nurec/scenes.json'):
            kind = scene['category']
            row = read(root / kind / 'rollouts.json')['edge']
            rows.append(dict(model=label, seed=seed, clip_id=scene['clip_id'],
                             rollout_uuid=row['rollout_uuid'], rollout_directory=row['directory']))
        target = RUN / 'scores' / label
        metrics = aggregate(rows, target, root / 'R-3/eval-config.yaml')
        outcomes = read(target / 'results-summary.json')['rollouts']
        by_scene = {v['scene_key'].split('@t0=')[0]: v for v in outcomes}
        output[label] = dict(metrics=metrics, cases={s['category']:by_scene[s['clip_id']]
                            for s in read(TASK / 'data/phase2-nurec/scenes.json')})
    (TASK / 'records/phase3-scores.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['R-3','R-4','I-3','score'])
    action = parser.parse_args().action
    if action == 'score':
        score()
    else:
        asyncio.run(check(action))
