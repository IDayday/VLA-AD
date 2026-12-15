"""Construct observation-matched scene pairs using only past ego states and commands."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from features_targets import HistoricalTrainTargets
from score_pack import PackedDriveSuprim, label_proxy


def observed_state(aux):
    history = aux[:, :12].reshape(-1, 4, 3)
    # Current-body-frame velocities and acceleration plus yaw rate over the last 0.5 s.
    yaw_rate = -2 * history[:, 2, 2]
    lateral_speed = -2 * history[:, 2, 1]
    return np.column_stack((aux[:, 16], aux[:, 17], aux[:, 18], aux[:, 19], yaw_rate,
                            lateral_speed, -2 * history[:, 2, 0], -history[:, 0, 2] / 1.5))


def command_keys(aux):
    bits = np.array([1, 2, 4, 8], np.int16)
    commands = aux[:, 12:16]
    if not np.all((commands == 0) | (commands == 1)):
        raise ValueError('Unexpected navigation-command encoding')
    return commands.astype(np.int16) @ bits


def scene_matches(aux, sessions, count):
    state = observed_state(aux)
    scales = np.array([1.5, 0.7, 1.3, 1.3, 0.12, 0.6, 1.6, 0.14])
    matched = np.full((len(aux), count), -1, dtype=np.int32)
    distances = np.full(matched.shape, np.inf, dtype=np.float32)
    cmd = command_keys(aux)
    for key in np.unique(cmd):
        group = np.flatnonzero(cmd == key)
        normalized = state[group] / scales
        tree = cKDTree(normalized)
        n = min(len(group), max(32, count * 6))
        if n < 2:
            continue
        dist, offsets = tree.query(normalized, k=n, workers=1)
        sources = group[offsets]
        for i, row in enumerate(group):
            valid = sessions[sources[i]] != sessions[row]
            candidates = sources[i, valid][:count]
            matched[row, :len(candidates)] = candidates
            distances[row, :len(candidates)] = dist[i, valid][:count]
    return matched, distances


def eligible_actions(aux, poses, count):
    # Short-horizon dynamics only. Future scene outcomes and expert trajectories do not enter.
    scale = np.array([1.6, 0.7, 2.5, 1.8, 0.18])
    half = poses[:, 0]
    one = poses[:, 1]
    accel = (one[:, :2] - 2 * half[:, :2]) * 4
    action = np.column_stack((2 * half[:, 0], 2 * half[:, 1], accel, 2 * half[:, 2]))
    state = observed_state(aux)
    query = np.column_stack((state[:, 0] + 0.25*state[:, 2], state[:, 1] + 0.25*state[:, 3],
                             state[:, 2], state[:, 3], state[:, 4]))
    _, ids = cKDTree(action / scale).query(query / scale, k=count, workers=1)
    return ids.astype(np.int32)


def states_and_labels(source, split, indices):
    if split == 'TRAIN':
        d = source.batch(indices)
        return d['aux'], d['gt']
    mapping = source.mapping[indices]
    aux = np.empty((len(indices), 24), dtype=np.float32)
    for rank in np.unique(mapping[:, 0]):
        select = mapping[:, 0] == rank
        offsets = mapping[select, 1]
        order, raw_state, _ = source.rank(rank)
        if not np.array_equal(order[offsets], indices[select]):
            raise ArithmeticError('Global-to-local feature identity mismatch')
        aux[select] = raw_state[offsets]
    return aux, None


def matched_context(args):
    rng = np.random.default_rng(args.seed)
    source = HistoricalTrainTargets()
    bank = PackedDriveSuprim(args.labels)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        indices = np.asarray(source.metadata['indices'][split], np.int64)
        if args.limit and len(indices) > args.limit:
            indices = np.sort(rng.choice(indices, size=args.limit, replace=False))
        aux, gt = states_and_labels(source, split, indices)
        entries = [source.metadata['rows'][i] for i in indices]
        token = np.array([row['token'] for row in entries]); session = np.array([row['session'] for row in entries]); log = np.array([row['log_name'] for row in entries]); frame = np.array([row['frame_index'] for row in entries])
        if len(set(token)) != len(token) or any(row['population'] != split for row in entries):
            raise ValueError('Population identity mismatch')
        matched, distance = scene_matches(aux, session, args.partners)
        plausible = eligible_actions(aux, bank.poses_2hz, args.local_actions)
        labels = np.array([bank.by_token[t] for t in token], np.int32)
        if not np.all((labels < bank.split_rows['TRAIN']) == (split == 'TRAIN')):
            raise ValueError('Different label/feature populations')
        data = dict(index=indices, token=token, session=session, log=log, frame=frame,
                    aux=aux, matched=matched, distance=distance, plausible=plausible, label_row=labels)
        if gt is not None:
            data['gt'] = gt
        path = args.output / f'{split}.npz'
        if path.exists():
            raise FileExistsError(path)
        with path.with_suffix('.pending').open('wb') as f:
            np.savez(f, **data)
        path.with_suffix('.pending').replace(path)
        print(split, len(token), int((matched[:, 0] >= 0).sum()), flush=True)


def reversal_audit(args):
    rng = np.random.default_rng(args.seed)
    bank = PackedDriveSuprim(args.labels)
    with np.load(args.context, allow_pickle=False) as p:
        data = {k: p[k] for k in ('token','matched','distance','session','aux','plausible')}
    common_pairs = []
    valid = np.flatnonzero(data['matched'][:, 0] >= 0)
    anchors = rng.choice(valid, size=min(args.pairs,len(valid)), replace=False)
    n = args.actions_per_pair
    rows = []
    cmd = command_keys(data['aux']); state = observed_state(data['aux'])
    for a in anchors:
        b = data['matched'][a, 0]
        if cmd[a] != cmd[b] or data['session'][a] == data['session'][b]:
            raise ValueError('Invalid match')
        # Intersection makes the local supports symmetric in the two scenarios.
        shared = np.intersect1d(data['plausible'][a], data['plausible'][b])
        if len(shared) < 2:
            continue
        xs = rng.integers(len(shared), size=n)
        ys = (xs + rng.integers(1,len(shared),size=n)) % len(shared)
        ids = np.concatenate((shared[xs], shared[ys]))
        value = np.stack([label_proxy(bank.targets(data['token'][i], ids)) for i in (a,b)])
        diff = value[:, :n] - value[:, n:]
        reversal = (diff[0] * diff[1] < 0) & (np.abs(diff).min(axis=0) >= args.margin)
        dist = np.linalg.norm(bank.poses_2hz[ids[:n], :, :2] - bank.poses_2hz[ids[n:], :, :2], axis=-1).mean(axis=1)
        oracle_adv = np.where(diff.prod(axis=0)<0, np.abs(diff).min(axis=0)/2, 0)
        common_pairs.append((str(data['token'][a]),str(data['token'][b])))
        rows.append((len(shared),abs(state[a,0]-state[b,0]),abs(state[a,4]-state[b,4]),data['distance'][a,0],reversal.mean(),(np.abs(diff).max(axis=0)>=args.margin).mean(),oracle_adv.mean(),dist.mean()))
    if not rows:
        raise ValueError('No matched pairs with shared actions')
    vals=np.array(rows); keys=['common_action_count','speed_gap_m_s','yaw_rate_gap_rad_s','match_distance','material_reversal_fraction','at_least_one_material_fraction','same_action_oracle_regret','paired_trajectory_displacement_m']
    result=dict(source=str(args.context),split=args.context.stem,owner='DriveSuprim eight-component training proxy',sampled_contexts=len(anchors),evaluated_context_pairs=len(rows),actions_per_pair=n,margin=args.margin,seed=args.seed,means=dict(zip(keys, vals.mean(axis=0).tolist())),medians=dict(zip(keys,np.median(vals,axis=0).tolist())),pair_identity_sha256=hashlib.sha256(json.dumps(common_pairs).encode()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='operation',required=True)
    m=sub.add_parser('prepare'); m.add_argument('--split',nargs='+',choices=['TRAIN','TUNE'],default=['TRAIN','TUNE']);m.add_argument('--limit',type=int);m.add_argument('--partners',type=int,default=8);m.add_argument('--local-actions',type=int,default=256)
    r=sub.add_parser('audit');r.add_argument('--context',type=Path,required=True);r.add_argument('--pairs',type=int,default=256);r.add_argument('--actions-per-pair',type=int,default=128);r.add_argument('--margin',type=float,default=.15)
    for parser in (m,r):
        parser.add_argument('--labels',type=Path,default=Path('results/drivesuprim-pack'));parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seed',type=int,default=270401)
    args=p.parse_args();(matched_context if args.operation=='prepare' else reversal_audit)(args)


if __name__=='__main__': main()
