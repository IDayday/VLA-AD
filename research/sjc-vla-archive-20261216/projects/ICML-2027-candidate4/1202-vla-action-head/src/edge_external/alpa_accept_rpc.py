"""Verify that AlpaSim's actual native driver response carries the recorded G2 plan."""
import argparse
import asyncio
from contextlib import aclosing
import hashlib
import json
from pathlib import Path
import sys

from alpasim_utils.geometry import pose_from_grpc
from alpasim_utils.logs import async_read_pb_log
import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / 'runtime/edge-external'
sys.path.append(str(HERE.parent))
from alpasim_contract import SEED, digest as sha, read, write


def fingerprint(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f'{tuple(array.shape)}:{array.dtype}'.encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


async def check_response(arm_root, receipt):
    trace = arm_root / 'input_trace' / f"{receipt['rollout_uuid']}.jsonl"
    with trace.open() as source:
        first = json.loads(next(source))
    asl = Path(receipt['rollout_directory']) / 'rollout.asl'
    seen_seed = False
    requested = None
    async with aclosing(async_read_pb_log(str(asl), raise_on_malformed=True)) as stream:
        async for record in stream:
            field = record.WhichOneof('log_entry')
            if field == 'driver_session_request':
                seen_seed = record.driver_session_request.random_seed == SEED
            elif field == 'driver_request':
                requested = record.driver_request.time_now_us
            elif field == 'driver_return' and record.driver_return.trajectory.poses:
                poses = record.driver_return.trajectory.poses
                t0 = first['t0_us']
                if (not seen_seed or requested != t0
                        or [item.timestamp_us for item in poses] != [t0 + k * 500_000 for k in range(9)]):
                    raise ValueError(f'Recorded driver response time or seed mismatch: {asl}')
                origin = pose_from_grpc(poses[0].pose).inverse()
                points = []
                for item in poses[1:]:
                    local = origin @ pose_from_grpc(item.pose)
                    xyz, _ = local.to_proto()
                    points.append([xyz[0], xyz[1], local.yaw()])
                action = np.asarray(first['plan'], dtype=np.float32)
                delta = np.asarray(points) - action
                delta[:, 2] = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
                error = float(np.max(np.abs(delta)))
                if fingerprint(action) != first['plan_sha256'] or error > .00012:
                    raise ValueError(f'Native response actions and frozen policy output differ by {error:.3g}: {asl}')
                return {'clip': receipt['clip_id'], 'arm': receipt['model'], 'session_id': receipt['rollout_uuid'],
                        'seed': SEED, 'first_t0_us': t0, 'submitted_poses': len(points), 'max_absolute_pose_error': error,
                        'response_sha256': fingerprint(np.frombuffer(record.driver_return.SerializeToString(deterministic=True), dtype=np.uint8)),
                        'trace_sha256': sha(trace), 'official_metrics_sha256': sha(asl.parent / 'metrics.parquet')}
    raise ValueError(f'No native driver response in {asl}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    if not root.is_relative_to(RUNTIME / 'alpasim'):
        raise ValueError('Need a run within the AlpaSim experiment directory')
    plan = read(root / 'plan.json')
    accepted = read(root / 'accepted.json')
    if accepted['plan_sha256'] != sha(root / 'plan.json'):
        raise ValueError('Expected matching accepted inputs')
    audits = []
    for rank in root.glob('rank-*'):
        for arm in plan['arms']:
            arm_root = rank / arm
            for source in sorted((arm_root / 'receipts').glob('*.json')):
                audits.append(asyncio.run(check_response(arm_root, read(source))))
    expected = {(case['clip_id'], arm) for case in plan['cases'] for arm in plan['arms']}
    if len(audits) != len(expected) or {(row['clip'], row['arm']) for row in audits} != expected:
        raise ValueError('Did not verify a native response for every accepted model and scene')
    write(root / 'native-rpc-proof.json', {'status': 'NATIVE_RPC_PLANS_VERIFIED', 'plan_sha256': accepted['plan_sha256'],
                                          'source_sha256': sha(Path(__file__)), 'records': audits})


if __name__ == '__main__':
    main()
