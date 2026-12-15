"""Audit the two delivered roles via the deployed singleton CPU entry and official NAVSIM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from anchor_explore import BENCH, digest, package, read, unchanged, validated_score
from bc_expand import array, atomic_file, bind, mapper
from hug_readout import module
from readout import TASK, apply
from recording_selection import per_scene


DELIVERY = TASK / 'delivery/edge-g2-ab-transfer'
OUT = TASK / 'runtime/edge-target-explore/ab-cpu-exact-replay'
PLAN = TASK / 'research/edge-ab-cpu-exact-replay.md'
ROLES = ('A', 'B')
RANKS = 10
COMPLETE = OUT / 'accepted.json'


def registration():
    frozen = read(DELIVERY / 'evidence.json')
    binding = BENCH / 'input-binding.json'
    identity = read(binding)['identity']
    for fld, sig in (('token','token_sha256'), ('index','index_sha256'), ('aux','past_aux_sha256')):
        path = TASK / 'runtime/corpus-raw/TEST' / (fld + '.npy')
        if digest(path) != identity[sig]:
            raise ValueError('Original full causal observation identity changed')
    if set(frozen['roles']) != set(ROLES) or read(DELIVERY / 'models.json') != {
            k: {'strategy': row['strategy'], 'primary_protocol': row['main_protocol'],
                'actor': row['actor'], 'policy': row['policy']} for k, row in frozen['roles'].items()}:
        raise ValueError('Audited actors differ from the frozen two-role package')
    for row in frozen['roles'].values():
        for receipt in (row['actor'], row['policy'], row['NAVTEST']['prediction'],
                        *(item['native'] for item in row['NAVTEST']['scores'].values())):
            if bind(TASK / receipt['path']) != receipt:
                raise ValueError('A frozen delivery identity or metric receipt changed')
    path = OUT / 'registered.json'
    unchanged(path, {'plan': bind(PLAN), 'delivery': bind(DELIVERY / 'evidence.json'), 'production_entry': bind(DELIVERY / 'predict.py'),
                    'manifest': bind(DELIVERY / 'models.json'), 'causal_inputs': bind(binding),
                    'science_code': bind(Path(__file__)), 'actors': frozen['roles'], 'native_coverage': 12146,
                    'cpu_batch_size': 1, 'actor_threads': 1, 'export_shards': RANKS})
    return read(path)


def slots(poses, scores, rule):
    """Observe the slot used by the signed rule, including its original tie break."""
    rows = np.arange(len(poses))
    joint = rule['column'] == 'joint'
    column = 0 if rule['column'] == 'v1' else 1
    utility = scores.mean(-1) if joint else scores[..., column]
    winner = utility.argmax(1)
    margin = scores[rows, winner, None] - scores
    loss = margin.max(-1) if joint else margin[..., column]
    delta = poses[:, :64] - poses[:, 64, None]
    yaw = np.abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))).mean(-1)
    distance = np.linalg.norm(delta[..., :2], axis=-1).mean(-1) + 1.5*yaw + 1e-7*(1-utility)
    selected = np.where(loss <= rule['epsilon'] + 1e-8, distance, np.inf).argmin(1)
    hard = apply(poses, scores, {**rule, 'alpha': 0.})
    if not np.array_equal(hard, poses[rows, selected]):
        raise ValueError('Diagnostic slot instrument changed the native hard choice')
    return selected


class Trace:
    def __init__(self, original):
        self.original = original
        self.selected = None

    def __call__(self, poses, scores, rule):
        self.selected = int(slots(poses, scores, rule)[0])
        return self.original(poses, scores, rule)


@torch.inference_mode()
def export_shard(rank):
    torch.set_num_threads(1)
    deployment = module('audited_full_live_ab_predict', DELIVERY / 'predict.py')
    actors = {role: deployment.load_policy(role) for role in ROLES}
    for actor in actors.values():
        actor.apply = Trace(actor.apply)
    observations = mapper('TEST')
    aux = array('TEST', 'aux')
    rows, commands, chosen = [], {role: [] for role in ROLES}, {role: [] for role in ROLES}
    for block in np.unique(observations.coordinates[:, 0])[rank::RANKS]:
        ids = np.flatnonzero(observations.coordinates[:, 0] == block)
        obs = observations.gather(ids)
        state = torch.from_numpy(aux[ids])
        rows.extend(ids.tolist())
        for n in range(len(ids)):
            for role, actor in actors.items():
                command = actor(obs['z'][n:n+1], obs['query'][n:n+1], state[n:n+1]).numpy()
                if command.shape != (1, 8, 3) or not np.isfinite(command).all():
                    raise ValueError('Invalid deployed singleton CPU trajectory')
                commands[role].append(command[0])
                chosen[role].append(actor.apply.selected)
    filename = OUT / 'shards' / f'{rank:02}.npz'
    payload = {'rows': np.asarray(rows, dtype=np.int64)}
    for role in ROLES:
        payload[role] = np.asarray(commands[role], dtype=np.float32)
        payload[f'{role}_slot'] = np.asarray(chosen[role], dtype=np.int8)
    atomic_file(filename, lambda f: np.savez(f, **payload))
    print(rank, len(rows), observations.plan_sha, flush=True)


def original_slots(strategies):
    from physical_eval import assets

    torch.set_num_threads(1)
    tokens, poses, _, probabilities, _ = assets('TEST')
    core = package().core
    samples = []
    for seed in (270991, 270992, 270993):
        forecast = BENCH / 'exports' / f'bc-{seed}' / 'official-predictions.json'
        proof = read(forecast.with_name('official-complete.json'))
        data = read(forecast)
        if (proof['rows'] != len(tokens) or proof['official_predictions_sha256'] != digest(forecast)
                or proof['weights_sha256'] != strategies['B']['weights'][f'bc-{seed}']['sha256']
                or set(data) != set(tokens)):
            raise ValueError('The actual original three BC reference traces differ')
        samples.append(torch.from_numpy(np.asarray([data[t] for t in tokens], dtype=np.float32)))
    reference = core.decode(core.encode(torch.stack(samples, dim=1)).mean(1)).numpy()
    options = {'A': poses, 'B': np.concatenate((poses[:, :64], reference[:, None]), axis=1)}
    old = {}
    for role in ROLES:
        r = strategies[role]
        old_file = read(TASK / r['NAVTEST']['prediction']['path'])
        command = np.asarray([old_file[t] for t in tokens], dtype=np.float32)
        if not np.array_equal(command.view(np.uint32), apply(options[role], probabilities, r['rule']).view(np.uint32)):
            raise ValueError(f'Unable to reconstruct the original selected slot without changing official commands: role {role}')
        old[role] = slots(options[role], probabilities, r['rule'])
    return tokens, old


def export():
    locked = registration()
    directory = OUT / 'shards'
    directory.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    def run(rank):
        subprocess.run([sys.executable, '-Bu', __file__, 'shard', '--rank', str(rank)], cwd=TASK, env=env, check=True)
    with ThreadPoolExecutor(RANKS) as workers:
        tuple(workers.map(run, range(RANKS)))
    tokens = array('TEST', 'token').astype(str)
    old_tokens, old_slots = original_slots(locked['actors'])
    location = {k: i for i, k in enumerate(old_tokens)}
    reorder = np.asarray([location[k] for k in tokens])
    plans = {r: np.empty((len(tokens), 8, 3), dtype=np.float32) for r in ROLES}
    new_slots = {r: np.full(len(tokens), -1, dtype=np.int8) for r in ROLES}
    seen = np.zeros(len(tokens), dtype=bool)
    for rank in range(RANKS):
        with np.load(directory / f'{rank:02}.npz', allow_pickle=False) as d:
            rows = d['rows']
            if len(np.unique(rows)) != len(rows) or seen[rows].any():
                raise ValueError('Conflicting canonical held observation order')
            for r in ROLES:
                plans[r][rows] = d[r]
                new_slots[r][rows] = d[f'{r}_slot']
            seen[rows] = True
    if len(set(tokens)) != 12146 or not seen.all() or any((v < 0).any() for v in new_slots.values()):
        raise ValueError('The full official replay is missing causal inputs')
    result={}
    for r in ROLES:
        policy = locked['actors'][r]
        original = read(TASK / policy['NAVTEST']['prediction']['path'])
        previous = np.asarray([original[t] for t in tokens], dtype=np.float32)
        delta = plans[r] - previous
        each_meter = np.linalg.norm(delta[..., :2], axis=-1).max(axis=1)
        each_rad = np.abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))).max(axis=1)
        old_slot = old_slots[r][reorder]
        switches = old_slot != new_slots[r]
        compare = OUT / f'{r}-by-token.npz'
        atomic_file(compare, lambda f: np.savez(f, tokens=tokens, old_slot=old_slot, cpu_slot=new_slots[r],
                    maximum_xy_m=each_meter, maximum_heading_rad=each_rad))
        pred = OUT / (policy['strategy'] + '.json')
        unchanged(pred, dict(zip(tokens.tolist(), plans[r].tolist(), strict=True)))
        result[r] = {'prediction': bind(pred), 'old_prediction': policy['NAVTEST']['prediction'], 'per_token': bind(compare),
                    'exact_commands': int(np.all(plans[r].view(np.uint32) == previous.view(np.uint32), axis=(1,2)).sum()),
                    'max_position_m': float(each_meter.max()), 'max_heading_rad': float(each_rad.max()),
                    'tokens_gt_1cm': int((each_meter > .01).sum()), 'slots_changed': int(switches.sum()),
                    'slots_changed_and_gt_1cm': int((switches & (each_meter > .01)).sum()),
                    'largest_position_difference_token': str(tokens[each_meter.argmax()])}
    unchanged(OUT / 'commands.json', {'frozen': bind(OUT / 'registered.json'), 'rows': len(tokens), 'roles': result})
    print(result, flush=True)


def score(protocol):
    command = read(OUT / 'commands.json')
    locked = read(OUT / 'registered.json')
    if command['frozen'] != bind(OUT / 'registered.json') or command['rows'] != 12146:
        raise ValueError('The emitted deployable command set lacks full signed coverage')
    final = OUT / protocol
    if not final.exists():
        with TemporaryDirectory(dir=OUT) as folder:
            new = Path(folder) / protocol
            argv = [sys.executable, '-Bu', 'src/score_policies.py', '--protocol', protocol, '--split', 'TEST',
                    '--workers', '10', '--verify-scenes', '16', '--output', str(new)]
            for role, actor in locked['actors'].items():
                desc = command['roles'][role]['prediction']
                action = TASK / desc['path']
                if bind(action) != desc:
                    raise ValueError('Changed full official commands')
                argv.extend(['--predictions', f'{actor["strategy"]}={action}'])
            subprocess.run(argv, cwd=TASK, check=True)
            new.rename(final)
    for role, actor in locked['actors'].items():
        print(role, validated_score(final / 'complete.json', actor['strategy'], command['roles'][role]['prediction']['sha256'], protocol), flush=True)


def accepted():
    locked = read(OUT / 'registered.json')
    ids = read(OUT / 'commands.json')
    population = None
    report = {}
    for role, actor in locked['actors'].items():
        strategy = actor['strategy']
        rec = dict(ids['roles'][role])
        if rec['prediction'] != bind(TASK / rec['prediction']['path']):
            raise ValueError('The prediction hash changed after both official scores')
        paths = {v: OUT / v / 'complete.json' for v in ('v1', 'v2')}
        frame2 = per_scene(paths['v2'].parent, read(paths['v2']), strategy)
        labels = frame2['log_name'].str.rsplit('_', n=2).str[0]
        if labels.nunique() != 44 or frame2['two_frame_extended_comfort'].notna().sum() != 10040:
            raise ValueError('Invalid true NAVSIM recording and EC coverage')
        if population is not None and not labels.equals(population):
            raise ValueError('The two signatures did not cover the same recordings')
        population = labels
        group, sizes = np.unique(labels, return_inverse=True, return_counts=True)[1:]
        rng = np.random.default_rng(271290)
        boot = rng.multinomial(len(sizes), np.full(len(sizes), 1/len(sizes)), size=10000)
        metrics = {}
        for protocol, source in paths.items():
            old_summary = actor['NAVTEST']['scores'][protocol]
            old_native = TASK / old_summary['native']['path']
            earlier = per_scene(old_native.parent, read(old_native), strategy)
            replay = per_scene(source.parent, read(source), strategy)
            if not earlier.index.equals(labels.index) or not replay.index.equals(labels.index):
                raise ValueError('CPU and historical scores used different official observations')
            if protocol == 'v2' and (not earlier.log_name.equals(replay.log_name)
                    or not earlier.two_frame_extended_comfort.notna().equals(replay.two_frame_extended_comfort.notna())):
                raise ValueError('CPU and historical v2 changed recording IDs or the valid EC set')
            cpu = validated_score(source, strategy, rec['prediction']['sha256'], protocol)
            diff = (replay.score - earlier.score).to_numpy() * 100
            intervals = ((boot @ np.bincount(group, weights=diff)) / (boot @ sizes))
            if not np.isclose(diff.mean(), cpu['value'] - old_summary['score'], atol=1e-8, rtol=0):
                raise ValueError('Paired true native outcome did not reproduce the reported score gap')
            metrics[protocol] = {'recorded': old_summary, 'cpu_exact': cpu, 'point_difference': float(diff.mean()),
                                 'paired_recording_ci95': np.quantile(intervals, (.025, .975)).tolist()}
        primary = actor['main_protocol']
        rec.update({'strategy': strategy, 'policy': actor['policy'], 'actor': actor['actor'], 'official': metrics,
                    'responsible_protocol': primary,'keeps_required_gate': metrics[primary]['cpu_exact']['value'] >= {'v1':94., 'v2':92.}[primary]})
        report[role] = rec
    unchanged(COMPLETE, {'status':'CPU_SINGLETON_NATIVE_NAVTEST_ACCEPTED','population':12146,'recordings':44,
                        'v2_valid_EC':10040,'v1_uses_EC':False,'registration':bind(OUT/'registered.json'),'roles':report})
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'shard', 'export', 'v1', 'v2', 'accepted'))
    parser.add_argument('--rank', type=int, choices=range(RANKS))
    option = parser.parse_args()
    if option.phase == 'shard':
        export_shard(option.rank)
    elif option.phase in ('v1','v2'):
        score(option.phase)
    else:
        {'prepare':registration,'export':export,'accepted':accepted}[option.phase]()
