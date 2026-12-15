"""Score full-A student action partitions with the verified causal World4Scorer adapter."""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import numpy as np

from scale_capture import (PLAN, ROOT, WORLD, admitted, bound_plan, key, part_rows, read, sha, write_json)
from external_export import DSW, gate_worker
from external_scorer import ExternalScorer, FORMULA, OWN, OUT, REFERENCE, compare, values
from export import CUDA_COUNT, teacher, write_arrays, write_bytes


CHUNK = 64
TAPE = {'teacher-latent.npy': ('latent_sha256', (64, 256)),
        'teacher-logits.npy': ('logits_sha256', (64, 6))}
STATE_LAYER = 'future_predictor(position_embedding, scene)+ego; scorer positional argument 2'


class ScorerTape:
    def __init__(self, scorer):
        self.scorer = scorer
        self.state = None
        scorer.model.scorer.register_forward_pre_hook(self.remember)

    def remember(self, _module, args):
        self.state = args[1]

    def scores(self, actions, row):
        self.state = None
        context = self.scorer.context(self.scorer.sensors(row))
        logits = self.scorer.scores(actions, context).cpu().numpy()
        if self.state is None or self.state.shape != (len(actions), 64, 256):
            raise ValueError('Missing all 64 candidate-conditioned states at the native scorer input')
        state = self.state.float().cpu().numpy().copy()
        if logits.shape != (len(actions), 64, 6) or logits.dtype != np.float32 or not np.isfinite(logits).all():
            raise ValueError('Invalid six author scorer logits')
        if not np.isfinite(state).all():
            raise ValueError('Nonfinite recorded World4Scorer state')
        return state, logits

    def replay(self, actions, state, expected):
        import torch

        to_device = lambda a: torch.as_tensor(a.copy(), dtype=torch.float32, device=self.scorer.device)
        with torch.inference_mode():
            raw = self.scorer.model.scorer(to_device(actions), to_device(state))[0]
            replayed = torch.stack([raw[k] for k in teacher.KEYS], dim=-1)
            result = compare(to_device(expected), replayed)
        if not result['exact_logits'] or not all(result['top1_equal']) or not all(result['full_ranking_equal']):
            raise ValueError('Serialized World4Scorer state failed raw scorer replay parity')
        return result


def save_npy(path, array):
    write_bytes(path, lambda stream: np.save(stream, array, allow_pickle=False))


def small_tape():
    import torch

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('The real tape smoke uses one DSW PPU')
    folder = ROOT / 'engineering-dsw'
    folder.mkdir(exist_ok=True, parents=True)
    source = OWN / 'fit/sft-g2/winner-271011'
    scored = OUT / 'sft-g2/winner-271011'
    source_info, scored_info = [read(p / 'complete.json') for p in (source, scored)]
    if (sha(source / 'actions.npz') != source_info['actions_sha256']
            or sha(scored / 'values.npz') != scored_info['values_sha256']
            or scored_info['input_actions_sha256'] != source_info['actions_sha256']):
        raise ValueError('The real small-panel G2 action/label contract differs')
    rows = footprints()
    want = [r['token'] for r in rows]
    with np.load(source / 'actions.npz', allow_pickle=False) as data:
        ordered = {token: i for i, token in enumerate(data['tokens'].tolist())}
        indices = [ordered[t] for t in want]
        poses = data['poses'][indices]
    with np.load(scored / 'values.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['tokens'][indices], want)
        expected = ref['values'][indices]
    tape = ScorerTape(ExternalScorer())
    outputs = [tape.scores(poses[i:i+1], row) for i, row in enumerate(rows)]
    states = np.concatenate([v[0] for v in outputs])
    logits = np.concatenate([v[1] for v in outputs])
    np.testing.assert_array_equal(values(logits), expected)
    save_npy(folder / 'teacher-latent.npy', states)
    save_npy(folder / 'teacher-logits.npy', logits)
    write_arrays(folder / 'teacher-values.npz', dict(tokens=np.asarray(want), values=values(logits)))
    write_arrays(folder / 'actions.npz', dict(tokens=np.asarray(want), poses=poses))
    disk = [np.load(folder / name, allow_pickle=False) for name in TAPE]
    verdicts = [tape.replay(poses[i:i+1], disk[0][i:i+1], disk[1][i:i+1]) for i in range(len(rows))]
    result = dict(status='accepted', count=len(rows), tokens=want, latent_layer=STATE_LAYER,
                  latent_dtype='float32', logit_names=list(teacher.KEYS), adapter=FORMULA,
                  actions_sha256=sha(folder / 'actions.npz'), values_sha256=sha(folder / 'teacher-values.npz'),
                  source_actions_sha256=source_info['actions_sha256'], input_weights_sha256=source_info['weights_sha256'],
                  source_values_sha256=scored_info['values_sha256'], same_original_student_values_bitwise=True,
                  all_raw_logits_and_ranks_exact=all(v['exact_logits'] for v in verdicts),
                  device_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  **{k:sha(folder / name) for name,(k,_) in TAPE.items()})
    write_json(folder / 'complete.json', result)
    print(result, flush=True)


def tape_gate(tape, rows, gate, rank):
    prior = DSW / 'native_logits.npz'
    with np.load(prior, allow_pickle=False) as fixture:
        token = fixture['tokens'][rank % len(fixture['tokens'])].item()
        expected = fixture['logits'][rank % len(fixture['tokens'])]
    with np.load(REFERENCE / 'teacher.npz', allow_pickle=False) as original:
        ids = original['tokens'].tolist()
        actions = original['proposals'][ids.index(token):ids.index(token)+1]
    row = next(r for r in rows if r['token'] == token)
    states, logits = tape.scores(actions, row)
    np.testing.assert_array_equal(logits[0], expected)
    path = gate / 'gate' / f'tape{rank:02d}.npz'
    write_arrays(path, dict(actions=actions, state=states, logits=logits))
    with np.load(path, allow_pickle=False) as disk:
        result = tape.replay(disk['actions'], disk['state'], disk['logits'])
    write_json(path.with_suffix('.json'), dict(token=token, file_sha256=sha(path), replay=result,
               layer=STATE_LAYER, dtype='float32'))


def inputs(part, plan):
    folder = ROOT / key(part)
    capture = read(folder / 'complete.json')
    rows, entry = part_rows(plan, part)
    expected = [r['token'] for r in rows]
    path = folder / 'actions.npz'
    if (capture['status'] != 'FULL_A_G2_FP32_PART_ACCEPTED' or capture['part'] != part
            or capture['seed'] != 271011 or capture['partition_sha256'] != entry['sha256']
            or capture['plan_sha256'] != sha(PLAN / 'complete.json') or capture['actions_sha256'] != sha(path)):
        raise ValueError(f'The registered full-A actions changed in {folder}')
    with np.load(path, allow_pickle=False) as data:
        tokens, poses = data['tokens'], data['poses']
    if (tokens.tolist() != expected or poses.shape != (len(rows), 64, 8, 3)
            or poses.dtype != np.float32 or not np.isfinite(poses).all()):
        raise ValueError(f'Invalid source action or row arrays in {folder}')
    return folder, capture, rows, expected, poses


def footprints():
    gate = read(DSW / 'complete.json')
    priority = WORLD / 'priority-fit'
    rows = read(priority / 'rows.json')
    selected = {p['token'] for p in gate['per_token']}
    if (gate['status'] != 'accepted' or gate['adapter'] != FORMULA or gate['native_scoring_horizon'] != 8
            or gate['cases'] != 8 or len(selected) != 8 or gate['max_native_logit_abs'] != 0
            or gate['outputs_sha256'] != sha(DSW / 'native_logits.npz')
            or read(priority / 'plan.json')['rows_sha256'] != sha(priority / 'rows.json')):
        raise ValueError('The frozen 8-case native DSW adapter proof changed')
    return [row for row in rows if row['token'] in selected]


def verify_sheet(path, tokens, *, tape=False):
    with np.load(path, allow_pickle=False) as data:
        required = {'tokens', 'values', *TAPE} if tape else {'tokens', 'values'}
        if set(data.files) != required or data['tokens'].tolist() != tokens:
            raise ValueError(f'Wrong World4Scorer student values or FIT row identity in {path}')
        array = data['values']
        stored = {name:data[name] for name in TAPE} if tape else {}
    if (array.shape != (len(tokens), 64, 2) or array.dtype != np.float32
            or not np.isfinite(array).all() or (array < 0).any() or (array > 1.000001).any()):
        raise ValueError(f'Bad author v1/v2.1 value array in {path}')
    for name, tape_value in stored.items():
        verify_tape(tape_value, name, len(tokens))
    return array, stored


def verify_tape(array, name, count):
    if (array.shape != (count, *TAPE[name][1]) or array.dtype != np.float32
            or not np.isfinite(array).all()):
        raise ValueError(f'Wrong frozen World4Scorer tape {name}')


def shard_paths(part, count):
    local = ROOT / 'work' / key(part)
    for i, start in enumerate(range(0, count, CHUNK)):
        yield i, slice(start, min(start+CHUNK, count)), local / f'chunk{i:05d}.npz'


def check_shard(location, expected, plan_sha, action_sha):
    commit = read(location.with_suffix('.json'))
    if (commit['plan_sha256'] != plan_sha or commit['actions_sha256'] != action_sha
            or commit['adapter'] != FORMULA or commit['values_sha256'] != sha(location)
            or commit['count'] != len(expected)):
        raise ValueError(f'World4Scorer immutable value block changed: {location}')
    array, tape = verify_sheet(location, expected, tape=True)
    return (array, tape), commit


def worker(parts, gate, rank):
    import torch

    admitted()
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Use one physical PPU per scoring rank')
    physical = str(torch.cuda.get_device_properties(0).uuid)
    plan = bound_plan()
    plan_sha = sha(PLAN / 'complete.json')
    tape = ScorerTape(ExternalScorer())
    fixtures = footprints()
    tape_gate(tape, fixtures, gate, rank)
    gate_worker(tape.scorer, fixtures, gate, rank, plan_sha, physical)
    for part in parts:
        _, info, rows, tokens, poses = inputs(part, plan)
        for idx, region, location in shard_paths(part, len(rows)):
            if idx % CUDA_COUNT != rank:
                continue
            with location.with_suffix('.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                receipt = location.with_suffix('.json')
                names = tokens[region]
                if receipt.is_file():
                    check_shard(location, names, plan_sha, info['actions_sha256'])
                    continue
                started = monotonic()
                result, states, raw_logits = [], [], []
                for i in range(region.start, region.stop):
                    state, logits = tape.scores(poses[i:i+1], rows[i])
                    result.append(values(logits)[0])
                    states.append(state[0])
                    raw_logits.append(logits[0])
                recorded = {'teacher-latent.npy': np.stack(states), 'teacher-logits.npy': np.stack(raw_logits)}
                write_arrays(location, dict(tokens=np.asarray(names), values=np.stack(result), **recorded))
                write_json(receipt, dict(count=len(names), values_sha256=sha(location), plan_sha256=plan_sha,
                    adapter=FORMULA, actions_sha256=info['actions_sha256'], gpu_uuid=physical,
                    gate_sha256=sha(gate / 'gate/accepted.json'), elapsed_s=monotonic()-started))
                print(key(part), idx, len(names), monotonic()-started, flush=True)


def accept_gate(folder, expected_sha, receipts):
    evidence = [read(p) for p in receipts]
    devices = {x['device'] for x in evidence}
    tokens = {x['token'] for x in evidence}
    if (len(devices) != CUDA_COUNT or len(tokens) != 8 or any(
            not x['full_native_bitwise'] or x['plan_sha256'] != expected_sha or x['native_scoring_horizon'] != 8
            or x['exact_fixture']['max_abs'] != 0 or not all(x['exact_fixture']['top1_equal'])
            for x in evidence)):
        raise ValueError('True 16-device World4Scorer parity failed')
    tape_proofs = [folder / 'gate' / f'tape{rank:02d}.json' for rank in range(CUDA_COUNT)]
    serialized = [read(p) for p in tape_proofs]
    if ({p['token'] for p in serialized} != tokens
            or any(p['file_sha256'] != sha(path.with_suffix('.npz')) or not p['replay']['exact_logits']
                   or not all(p['replay']['full_ranking_equal']) or not all(p['replay']['top1_equal'])
                   or p['dtype'] != 'float32' or p['layer'] != STATE_LAYER
                   for path, p in zip(tape_proofs, serialized, strict=True))):
        raise ValueError('16 physical PPUs did not reproduce serialized scorer inputs')
    write_json(folder / 'gate/accepted.json', dict(status='accepted', devices=sorted(devices), cases=sorted(tokens),
              native_max_abs=0., plan_sha256=expected_sha, adapter=FORMULA,
              saved_state_to_scorer_bitwise=True, latent_dtype='float32', latent_layer=STATE_LAYER,
              tape_receipts_sha256=[sha(p) for p in tape_proofs]))


def verify_part(part, plan):
    folder, info, _, tokens, _ = inputs(part, plan)
    dst = folder / 'teacher-values.npz'
    proof = read(folder / 'teacher-complete.json')
    if (proof['status'] != 'accepted' or proof['count'] != len(tokens) or proof['actions_sha256'] != info['actions_sha256']
            or proof['values_sha256'] != sha(dst) or proof['adapter'] != FORMULA
            or proof['weights_sha256'] != info['weights_sha256'] or proof['native_gate_max_abs'] != 0
            or proof['plan_sha256'] != info['plan_sha256'] or proof['author_v2_comfort'] != 2.1
            or not proof['saved_state_to_scorer_bitwise'] or proof['latent_dtype'] != 'float32'):
        raise ValueError(f'Published World4Scorer student labels do not verify: {folder}')
    verify_sheet(dst, tokens)
    for name, (field, _) in TAPE.items():
        artifact = folder / name
        if proof[field] != sha(artifact):
            raise ValueError(f'Changed World4Scorer tape artifact: {artifact}')
        verify_tape(np.load(artifact, mmap_mode='r', allow_pickle=False), name, len(tokens))
    return proof


def publish(part, plan, gate):
    folder, capture, rows, tokens, _ = inputs(part, plan)
    if (folder / 'teacher-complete.json').is_file():
        verify_part(part, plan)
        return
    action = capture['actions_sha256']
    plan_sha = capture['plan_sha256']
    chunks = list(shard_paths(part, len(rows)))
    committed = [check_shard(p, tokens[slice_], plan_sha, action) for _, slice_, p in chunks]
    path = folder / 'teacher-values.npz'
    values_array = np.concatenate([array for (array, _), _ in committed])
    write_arrays(path, dict(tokens=np.asarray(tokens), values=values_array))
    for name in TAPE:
        array = np.concatenate([tapes[name] for (_, tapes), _ in committed])
        save_npy(folder / name, array)
    proof = dict(status='accepted', count=len(tokens), part=part, adapter=FORMULA, seed=271011,
                 slots=64, author_v2_comfort=2.1, plan_sha256=plan_sha, actions_sha256=action,
                 weights_sha256=capture['weights_sha256'], values_sha256=sha(path),
                 native_gate_sha256=sha(gate / 'gate/accepted.json'), native_gate_max_abs=0.,
                 latent_dtype='float32', latent_layer=STATE_LAYER, saved_state_to_scorer_bitwise=True,
                 logit_names=list(teacher.KEYS), **{field:sha(folder / name) for name,(field,_) in TAPE.items()},
                 reused_value_rows=0, whole_candidate_menu=True,
                 source_assets_sha256=sha(teacher.ROOT / 'source.json'),
                 retained_chunk_receipts_sha256=[sha(p.with_suffix('.json')) for _,_,p in chunks],
                 physical_devices=sorted({commit['gpu_uuid'] for _, commit in committed}))
    write_json(folder / 'teacher-complete.json', proof)
    verify_part(part, plan)
    for _, _, p in chunks:
        p.unlink()
    print(key(part), 'teacher accepted', len(tokens), flush=True)


def launch(parts):
    node = admitted()
    plan = bound_plan()
    pending = []
    for part in parts:
        if (ROOT / key(part) / 'teacher-complete.json').is_file():
            verify_part(part, plan)
        else:
            inputs(part, plan)
            (ROOT / 'work' / key(part)).mkdir(exist_ok=True, parents=True)
            pending.append(part)
    if not pending:
        return
    gate = ROOT / 'work' / os.environ['COMPUTE_POOL_TASK']
    for name in ('gate', 'logs'):
        (gate / name).mkdir(exist_ok=True, parents=True)
    packed = [str(i) for i in pending]
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != CUDA_COUNT or len(cpus) < CUDA_COUNT:
        raise RuntimeError('Scale World4Scorer needs a real 16-device allocation')
    start = monotonic()
    plan_sha = sha(PLAN / 'complete.json')
    readbacks = [gate / 'gate' / f'rank{rank:02d}.json' for rank in range(CUDA_COUNT)]
    with ExitStack() as streams:
        children = {}
        try:
            for rank, device in enumerate(devices):
                logfile = streams.enter_context((gate / 'logs' / f'rank{rank:02d}.log').open('a'))
                cpu_list = ','.join(map(str, cpus[rank::CUDA_COUNT]))
                argv = ['taskset', '-c', cpu_list, sys.executable, '-Bu', __file__, 'worker',
                        '--gate', str(gate), '--rank', str(rank), '--parts', *packed]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE='1',
                           TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                children[rank] = subprocess.Popen(argv, stdout=logfile, stderr=subprocess.STDOUT, env=env)
            while children:
                for rank, child in list(children.items()):
                    ret = child.poll()
                    if ret is not None:
                        if ret != 0:
                            raise RuntimeError(f'World4Scorer rank {rank} exited {ret}: {gate / "logs"}')
                        del children[rank]
                if not (gate / 'gate/accepted.json').is_file() and all(x.is_file() for x in readbacks):
                    accept_gate(gate, plan_sha, readbacks)
                for part in pending:
                    count = plan['parts'][key(part)]['count']
                    if not (ROOT / key(part) / 'teacher-complete.json').exists() and all(
                            path.with_suffix('.json').is_file() for _, _, path in shard_paths(part, count)):
                        publish(part, plan, gate)
                if children:
                    sleep(.5)
        finally:
            for child in children.values():
                if child.poll() is None:
                    child.terminate()
            for child in children.values():
                child.wait()
    for part in pending:
        verify_part(part, plan)
    print(node, pending, monotonic()-start, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'launch', 'worker', 'verify'))
    parser.add_argument('--parts', nargs='+', type=int, choices=range(16))
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--rank', type=int)
    opts = parser.parse_args()
    if opts.mode == 'smoke':
        small_tape()
        sys.exit(0)
    if not opts.parts or len(set(opts.parts)) != len(opts.parts):
        parser.error('Expected one or more distinct fixed FIT partitions')
    if opts.mode == 'launch':
        smoke = read(ROOT / 'engineering-dsw/complete.json')
        if (smoke['status'] != 'accepted' or smoke['count'] < 4 or not smoke['all_raw_logits_and_ranks_exact']
                or smoke['latent_dtype'] != 'float32' or smoke['latent_layer'] != STATE_LAYER):
            raise ValueError('Require the real DSW persisted scorer-input acceptance')
        launch(opts.parts)
    elif opts.mode == 'worker':
        worker(opts.parts, opts.gate, opts.rank)
    else:
        admitted()
        identity = bound_plan()
        pieces = {key(part): verify_part(part, identity) for part in opts.parts}
        if set(opts.parts) == set(range(16)) and sum(item['count'] for item in pieces.values()) == 72075:
            write_json(ROOT / 'teacher-complete.json', dict(status='FULL_A_W4S_ON_S_ACCEPTED',
                count=72075, parts={k: v['values_sha256'] for k, v in pieces.items()}, adapter=FORMULA,
                plan_sha256=sha(PLAN / 'complete.json'), seed=271011))
