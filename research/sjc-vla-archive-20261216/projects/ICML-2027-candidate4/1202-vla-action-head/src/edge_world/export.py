"""Gate and export the frozen single-frame public teacher on authorized FIT cases."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from time import monotonic, process_time, sleep

import numpy as np

import teacher


ROOT = teacher.ROOT / 'exports'
ROSTER = teacher.TASK / 'runtime/edge-priority-panel'
CROSSWALK = teacher.TASK / 'runtime/public_planner_teacher/author-project-token-crosswalk.npz'
REFERENCE = teacher.ROOT / 'smoke-cuda-b1'
CUDA_COUNT = 16
KEYS = ('tokens', 'proposals', 'logits', 'selected')
CHUNK = 64
FORMAT = 'world4scorer-7814310e-native-single-frame-v1'
PARTS = ('full-fit-part-1', 'full-fit-part-2', 'full-fit-part-3')


def read(path):
    return json.loads(path.read_bytes())


def write_bytes(path, writer):
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.' + path.name + '.', delete=False) as target:
        temporary = Path(target.name)
        try:
            writer(target)
            target.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f'Existing immutable identity differs: {path}')
    if not path.exists():
        write_bytes(path, lambda target: target.write(payload))


def write_arrays(path, arrays):
    write_bytes(path, lambda target: np.savez(target, **arrays))


def fit_binding():
    expected = read(ROSTER / 'complete.json')
    if teacher.sha(CROSSWALK) != expected['author_source_sha256']:
        raise ValueError('Frozen FIT crosswalk changed')
    with np.load(CROSSWALK, allow_pickle=False) as index:
        selected = (index['project_split'].astype(str) == 'TRAIN') & (index['author_split'].astype(str) == 'train')
        fit = index['token'][selected].astype(str).tolist()
        fit_recordings = np.unique(index['session'][selected]).size
    panel = read(ROSTER / 'fit.json')
    if (teacher.sha(ROSTER / 'fit.json') != expected['sha256']['fit'] or len(set(panel)) != 5120
            or len(set(fit)) != 72075 or fit_recordings != 85 or not set(panel).issubset(fit)):
        raise ValueError('Missing FIT-only selection or token uniqueness')
    return expected, fit, panel


def ordered_rows(tokens):
    return sorted(teacher.source_rows(tokens), key=lambda r: (r['raw_path'], r['frame_index'], r['token']))


def bind_plan(root, cohort):
    root.mkdir(parents=True, exist_ok=True)
    expected, fit, panel = fit_binding()
    extra = {}
    if cohort in PARTS:
        base = ROOT / 'priority-fit'
        prior = read(base / 'complete.json')
        if prior['status'] != 'accepted' or prior['count'] != 5120 or teacher.sha(base / 'teacher.npz') != prior['teacher_npz_sha256']:
            raise ValueError('The original 5,120 FIT output cannot be reused')
        panel_set = set(panel)
        all_remaining = ordered_rows([t for t in fit if t not in panel_set])
        boundaries = [0]
        candidates = [i for i in range(1, len(all_remaining))
                      if all_remaining[i - 1]['raw_path'] != all_remaining[i]['raw_path']]
        for i in (1, 2):
            target = len(all_remaining) * i / len(PARTS)
            boundaries.append(min(candidates, key=lambda k: (abs(k - target), k)))
        boundaries.append(len(all_remaining))
        n = PARTS.index(cohort)
        ordered = all_remaining[boundaries[n]:boundaries[n + 1]]
        dsw = set(read(REFERENCE / 'complete.json')['tokens'])
        extra = dict(reused_teacher_sha256=prior['teacher_npz_sha256'],
                     reference_rows=[r for r in read(base / 'rows.json') if r['token'] in dsw],
                     partition_counts=[b - a for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)])
    else:
        ordered = ordered_rows(panel if cohort == 'priority-fit' else fit)
    keys = ('token', 'raw_path', 'sensor_root', 'frame_index', 'index', 'log_name')
    rows = [{key: row[key] for key in keys} for row in ordered]
    file = root / 'rows.json'
    write_json(file, rows)
    evidence = read(REFERENCE / 'complete.json')
    frozen = dict(format=FORMAT, cohort=cohort, count=len(rows), chunk=CHUNK, devices=CUDA_COUNT, batch=1,
                  cropped_waypoints=8, candidates=64, logit_names=list(teacher.KEYS),
                  rows_sha256=teacher.sha(file), crosswalk_sha256=expected['author_source_sha256'],
                  priority_fit_sha256=expected['sha256']['fit'], teacher_sha256=teacher.sha(Path(teacher.__file__)),
                  upstream_identity_sha256=teacher.sha(teacher.ROOT / 'source.json'),
                  public_observer_sha256=teacher.sha(teacher.SRC / 'public_planner_teacher.py'),
                  dsw_reference_sha256=evidence['actual_array_sha256'], dsw_tokens=evidence['tokens'],
                  note='TRAIN and author FIT only; raw manifest contains no simulated labels', **extra)
    write_json(root / 'plan.json', frozen)
    return frozen


def validated_rows(root):
    plan = read(root / 'plan.json')
    paths = {'rows_sha256': root / 'rows.json', 'teacher_sha256': Path(teacher.__file__),
             'upstream_identity_sha256': teacher.ROOT / 'source.json', 'dsw_reference_sha256': REFERENCE / 'teacher.npz',
             'public_observer_sha256': teacher.SRC / 'public_planner_teacher.py'}
    if plan['format'] != FORMAT or any(teacher.sha(path) != plan[key] for key, path in paths.items()):
        raise ValueError('The World4Scorer assets differ from the frozen plan')
    return plan, read(root / 'rows.json')


def batches(rows, size):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def arrays(path, expected_tokens):
    with np.load(path, allow_pickle=False) as loaded:
        if set(loaded.files) != set(KEYS):
            raise ValueError(f'Unexpected World4Scorer payload: {path}')
        result = {key: loaded[key] for key in KEYS}
    n = len(expected_tokens)
    if (result['tokens'].tolist() != expected_tokens or result['proposals'].shape != (n, 64, 8, 3)
            or result['logits'].shape != (n, 64, 6) or result['selected'].shape != (n, 2)
            or (result['selected'] < 0).any() or (result['selected'] >= 64).any()
            or not np.isfinite(result['proposals']).all() or not np.isfinite(result['logits']).all()):
        raise ValueError(f'Invalid World4Scorer token, shape, logit or proposal: {path}')
    return result


def predict(rows, model, *, verify, inference_device='cuda'):
    output = []
    host = device = 0.
    for row in rows:
        item, timing = teacher.forward([row], model, inference_device, verify)
        output.append(item)
        host += timing['prepare']
        device += timing['forward']
    return {k: np.concatenate([r[k] for r in output]) for k in KEYS}, host, device


def worker(root, rank):
    import torch

    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'PPU-ZW810E':
        raise RuntimeError('Expected one actual PPU per feature rank')
    props = torch.cuda.get_device_properties(0)
    plan, rows = validated_rows(root)
    plan_sha = teacher.sha(root / 'plan.json')
    model = teacher.initialise('cuda')
    gate_rows = {row['token']: row for row in plan.get('reference_rows', rows) if row['token'] in plan['dsw_tokens']}
    gate = root / 'gate' / f'rank{rank:02d}.npz'
    data, host, device = predict([gate_rows[t] for t in plan['dsw_tokens']], model, verify=True)
    write_arrays(gate, data)
    write_json(gate.with_suffix('.json'), dict(passed_native_predict_step=True, device=str(props.uuid),
               file_sha256=teacher.sha(gate), plan_sha256=plan_sha, prepare_s=host, verify_s=device))
    deadline = monotonic() + 120
    acceptance = root / 'gate' / 'accepted.json'
    while not acceptance.is_file():
        if monotonic() > deadline:
            raise TimeoutError('The 16-card teacher parity gate did not complete')
        sleep(.2)
    if read(acceptance)['plan_sha256'] != plan_sha:
        raise ValueError('Engineering gate plan mismatch')
    for i, chunk in list(enumerate(batches(rows, CHUNK)))[rank::CUDA_COUNT]:
        location = root / 'chunks' / f'chunk{i:05d}.npz'
        receipt = location.with_suffix('.json')
        with location.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.is_file():
                old = read(receipt)
                if old['plan_sha256'] != plan_sha or old['sha256'] != teacher.sha(location):
                    raise ValueError(f'Unmatched completed chunk: {location}')
                arrays(location, [r['token'] for r in chunk])
                continue
            start, cpu = monotonic(), process_time()
            result, host, device = predict(chunk, model, verify=False)
            write_arrays(location, result)
            write_json(receipt, dict(sha256=teacher.sha(location), count=len(chunk), device=str(props.uuid),
                       plan_sha256=plan_sha, prepare_s=host, forward_s=device,
                       elapsed_s=monotonic() - start, cpu_s=process_time() - cpu,
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
            print(f'{location.name}: {len(chunk)} rows, {monotonic() - start:.2f}s', flush=True)


def verify_gate(root, plan):
    plan_sha = teacher.sha(root / 'plan.json')
    dsw = arrays(REFERENCE / 'teacher.npz', plan['dsw_tokens'])
    devices, maximum = set(), dict(proposals=0., logits=0.)
    for rank in range(CUDA_COUNT):
        path = root / 'gate' / f'rank{rank:02d}.npz'
        row = read(path.with_suffix('.json'))
        if not row['passed_native_predict_step'] or row['plan_sha256'] != plan_sha or row['file_sha256'] != teacher.sha(path):
            raise ValueError(f'Wrong official predict_step gate receipt: {path}')
        current = arrays(path, plan['dsw_tokens'])
        if not np.array_equal(current['selected'], dsw['selected']):
            raise ValueError(f'Official selection differs from DSW: {path}')
        for key in maximum:
            maximum[key] = max(maximum[key], float(np.abs(current[key] - dsw[key]).max()))
            if not np.array_equal(current[key], dsw[key]):
                raise ValueError(f'Native {key} differ from DSW in batch-one replay: {path}')
        devices.add(row['device'])
    if len(devices) != CUDA_COUNT:
        raise ValueError('World4Scorer gate did not cover 16 distinct physical devices')
    write_json(root / 'gate' / 'accepted.json', dict(status='accepted', plan_sha256=plan_sha, devices=sorted(devices),
               observed_cases=len(plan['dsw_tokens']), bitwise_equal_to_dsw=True, max_abs=maximum))


def merge(root, plan, rows, started):
    plan_sha = teacher.sha(root / 'plan.json')
    parts, commits, devices = [], [], set()
    for i, chunk in enumerate(batches(rows, CHUNK)):
        file = root / 'chunks' / f'chunk{i:05d}.npz'
        receipt = read(file.with_suffix('.json'))
        if receipt['plan_sha256'] != plan_sha or receipt['count'] != len(chunk) or receipt['sha256'] != teacher.sha(file):
            raise ValueError(f'Changed World4Scorer chunk: {file}')
        parts.append(arrays(file, [r['token'] for r in chunk]))
        commits.append(receipt)
        devices.add(receipt['device'])
    combined = {k: np.concatenate([part[k] for part in parts]) for k in KEYS}
    identity = combined['tokens']
    if identity.size != plan['count'] or np.unique(identity).size != plan['count'] or len(devices) != CUDA_COUNT:
        raise ValueError('FIT scenes or physical devices were lost or duplicated')
    ordered = np.arange(len(rows))
    for i, metric in enumerate(('v1', 'v2')):
        combined[metric + '_plan'] = combined['proposals'][ordered, combined['selected'][:, i]]
    combined.update(log_name=np.asarray([r['log_name'] for r in rows]), token_sort_idx=np.argsort(identity),
                    index=np.asarray([r['index'] for r in rows]), frame_index=np.asarray([r['frame_index'] for r in rows]))
    output = root / 'teacher.npz'
    write_arrays(output, combined)
    elapsed = monotonic() - started
    result = dict(status='accepted', cohort=plan['cohort'], count=len(rows), node=socket.gethostname(),
                  devices=sorted(devices), gate_sha256=teacher.sha(root / 'gate' / 'accepted.json'),
                  plan_sha256=plan_sha, teacher_npz_sha256=teacher.sha(output), scene_rows_sha256=plan['rows_sha256'],
                  preparation_worker_s=sum(c['prepare_s'] for c in commits), gpu_forward_worker_s=sum(c['forward_s'] for c in commits),
                  cpu_worker_s=sum(c['cpu_s'] for c in commits), elapsed_s=elapsed, scenes_per_s=len(rows) / elapsed,
                  largest_worker_peak_allocated_mib=max(c['peak_allocated_mib'] for c in commits))
    write_json(root / 'complete.json', result)
    print(result, flush=True)


def merge_full(root):
    root.mkdir(parents=True, exist_ok=True)
    _, fit, panel = fit_binding()
    cohort = ['priority-fit', *PARTS]
    payloads, rows, identity = [], [], {}
    expected_files = set(KEYS) | {'v1_plan', 'v2_plan', 'log_name', 'token_sort_idx', 'index', 'frame_index'}
    for name in cohort:
        folder = ROOT / name
        plan, picked = validated_rows(folder)
        accepted = read(folder / 'complete.json')
        path = folder / 'teacher.npz'
        checksum = teacher.sha(path)
        if (accepted['status'] != 'accepted' or accepted['teacher_npz_sha256'] != checksum
                or accepted['plan_sha256'] != teacher.sha(folder / 'plan.json') or accepted['count'] != len(picked)
                or plan['cohort'] != name or plan['count'] != len(picked)):
            raise ValueError(f'Part {name} failed immutable FIT binding')
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != expected_files or z['tokens'].tolist() != [r['token'] for r in picked]:
                raise ValueError(f'Wrong token order or field set: {path}')
            for metric, column in (('v1_plan', 0), ('v2_plan', 1)):
                if not np.array_equal(z[metric], z['proposals'][np.arange(len(picked)), z['selected'][:, column]]):
                    raise ValueError(f'Invalid selected trajectory: {path}')
            payloads.append({k: z[k] for k in z.files if k != 'token_sort_idx'})
        identity[name] = dict(rows=len(picked), data_sha256=checksum,
                              acceptance_sha256=teacher.sha(folder / 'complete.json'),
                              plan_sha256=accepted['plan_sha256'])
        if name != 'priority-fit' and plan['reused_teacher_sha256'] != identity['priority-fit']['data_sha256']:
            raise ValueError('A partial FIT plan used a different 5,120-scene reference')
        rows.extend(picked)
    keys = [r['token'] for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(fit) or set(payloads[0]['tokens']) != set(panel):
        raise ValueError('Parts and the reused FIT panel do not form the authorized 72,075 unique tokens')
    final_order = sorted(range(len(rows)), key=lambda i: (rows[i]['raw_path'], rows[i]['frame_index'], rows[i]['token']))
    combined = {k: np.concatenate([p[k] for p in payloads])[final_order] for k in payloads[0]}
    combined['token_sort_idx'] = np.argsort(combined['tokens'])
    if not np.array_equal(combined['tokens'][combined['token_sort_idx']], np.sort(np.asarray(fit))):
        raise ValueError('Final token reordering changed the FIT roster')
    raw_index = {t: i for i, t in enumerate(combined['tokens'])}
    original_rows = [raw_index[t] for t in payloads[0]['tokens']]
    for k, old in payloads[0].items():
        if not np.array_equal(combined[k][original_rows], old):
            raise ValueError(f'The reused 5,120 FIT arrays changed: {k}')
    total = root / 'teacher.npz'
    write_arrays(total, combined)
    write_json(root / 'complete.json', dict(status='accepted-full-fit', cohort='author-train-and-project-TRAIN',
        original_recordings=85, count=len(keys), recomputed_count=len(keys) - len(panel), reused_count=len(panel),
        per_token_reordered=True, reused_arrays_bitwise_identical=True, partitions=identity,
        unified_sha256=teacher.sha(total), token_roster_sha256=teacher.sha(CROSSWALK)))
    print(f'Full World4Scorer FIT accepted: {total}', flush=True)


def launch(root, cohort):
    if os.environ.get('COMPUTE_POOL_NODE') != 'dlc1y655hnd6ohva-master-0':
        raise RuntimeError('World4Scorer runs only on its authorized DLC')
    started = monotonic()
    plan = bind_plan(root, cohort)
    _, rows = validated_rows(root)
    cpus = sorted(os.sched_getaffinity(0))
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices)) != CUDA_COUNT or len(cpus) < CUDA_COUNT:
        raise RuntimeError('Expected a real 16-card allocation and host CPUs')
    for d in ('chunks', 'gate', 'logs'):
        (root / d).mkdir(exist_ok=True)
    processes = {}
    with ExitStack() as files:
        try:
            for rank, device in enumerate(devices):
                target = files.enter_context((root / 'logs' / f'rank{rank:02d}.log').open('a'))
                command = ['taskset', '-c', ','.join(map(str, cpus[rank::CUDA_COUNT])), sys.executable, '-Bu', __file__,
                           'worker', str(root), '--rank', str(rank)]
                processes[rank] = subprocess.Popen(command, stdout=target, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                             PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
            gate = root / 'gate' / 'accepted.json'
            while processes:
                for rank, proc in list(processes.items()):
                    rc = proc.poll()
                    if rc is not None:
                        if rc:
                            raise RuntimeError(f'Teacher lane {rank} failed, see {root / "logs" / f"rank{rank:02d}.log"}')
                        del processes[rank]
                if not gate.is_file() and all((root / 'gate' / f'rank{rank:02d}.json').is_file() for rank in range(CUDA_COUNT)):
                    verify_gate(root, plan)
                if processes:
                    sleep(.5)
        finally:
            for proc in processes.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes.values():
                proc.wait()
    merge(root, plan, rows, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'launch', 'worker', 'merge-full'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--cohort', choices=('priority-fit', *PARTS), default='priority-fit')
    parser.add_argument('--rank', type=int)
    a = parser.parse_args()
    root = a.root.resolve()
    if not root.is_relative_to(ROOT.resolve()):
        parser.error(f'Output must be under {ROOT}')
    if a.command == 'merge-full':
        merge_full(root)
    elif a.command == 'plan':
        print(bind_plan(root, a.cohort))
    elif a.command == 'worker':
        worker(root, a.rank)
    else:
        launch(root, a.cohort)


if __name__ == '__main__':
    main()
