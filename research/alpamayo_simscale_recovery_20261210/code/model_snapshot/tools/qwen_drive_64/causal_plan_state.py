"""Observed-time causal state; the previous trajectory is always model output."""
from collections import defaultdict
from functools import lru_cache
import sqlite3

import numpy as np
import torch


def context_key(row):
    return row.get('causal_context_id', str(row.get('stage', 'original'))+':'+row.get('log_name', 'closed_loop'))


def timestamp(row):
    if 'timestamp' in row:
        return int(row['timestamp'])
    history = row.get('source_history_timestamps')
    return int(history[-1]) if history is not None and len(history) else None


def previous_inputs(row, previous=None):
    result = dict(previous_trajectory=torch.zeros(8, 3), previous_ego=torch.zeros(8),
                  previous_origin=torch.zeros(3), plan_delta_seconds=torch.tensor(.5),
                  previous_plan_valid=torch.tensor(False))
    now = timestamp(row)
    if previous is None or now is None or previous['timestamp'] is None or previous['context'] != context_key(row):
        return result
    delta = (now-previous['timestamp'])/1e6
    if not 0. < delta <= .55:
        return result
    times = np.asarray(row['source_history_timestamps'], dtype=np.float64)
    times = (times-times[-1])/1e6
    poses = np.asarray([s['ego_pose'] for s in row['ego_statuses']], dtype=np.float64)
    poses[:, 2] = np.unwrap(poses[:, 2])
    if -delta < times[0]:
        return result
    origin = np.asarray([np.interp(-delta, times, poses[:, j]) for j in range(3)], dtype=np.float32)
    result.update(previous_trajectory=torch.as_tensor(previous['trajectory'], dtype=torch.float32),
                  previous_ego=torch.as_tensor(previous['ego'], dtype=torch.float32),
                  previous_origin=torch.from_numpy(origin), plan_delta_seconds=torch.tensor(delta),
                  previous_plan_valid=torch.tensor(True))
    return result


def committed_plan(row, trajectory):
    status = row['ego_statuses'][-1]
    return dict(trajectory=np.asarray(trajectory, dtype=np.float32).copy(),
                ego=np.concatenate([np.asarray(status[k], dtype=np.float32) for k in
                                    ('ego_velocity','ego_acceleration','driving_command')]),
                context=context_key(row), timestamp=timestamp(row))


@lru_cache(maxsize=4)
def log_shards(database, shard_count):
    """Whole logs stay together; balance sizes without looking at outcomes."""
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as con:
        rows = con.execute("SELECT token,log_name,json_extract(payload,'$.timestamp') FROM scenes").fetchall()
    groups = defaultdict(list)
    for token, log, ts in rows:
        groups[log].append((int(ts), token))
    assigned, sizes = [[] for _ in range(shard_count)], [0]*shard_count
    for log in sorted(groups, key=lambda key: (-len(groups[key]), key)):
        slot = min(range(shard_count), key=lambda index: (sizes[index], index))
        ordered = [token for _, token in sorted(groups[log])]
        assigned[slot].append(ordered)
        sizes[slot] += len(ordered)
    return assigned
