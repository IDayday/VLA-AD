"""Plan, extract, and verify the project NAVSIM Edge representations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic, process_time, time

import numpy as np


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
RUNTIME = TASK / 'runtime/edge_backbone'
ORIGINAL = TASK / 'runtime/qwen_native_tiles_full_plan'
ALPA = Path('/mnt/workspace/Alpamayo')
RELEASE = ALPA / 'public/models/Alpamayo2-Edge'
ARCHIVE = ALPA / '1126-edge-single-85/checkpoints/v023-stock-rig-motion'
SPLITS = {'TRAIN': 85813, 'TUNE': 17475, 'TEST': 12146}
KEYS = ('token', 'index', 'raw_path', 'sensor_root', 'frame_index')
FORMAT = 'alpamayo2-edge-causal-spatial-v1'
FRAME_ORDER = np.repeat([0, 1, 2, 3, 5, 6], [3, 5, 3, 3, 3, 5])
SPECS = {
    'token': ('S16', ()), 'index': ('int64', ()), 'z': ('uint16', (132, 2048)),
    'query': ('uint16', (2048,)), 'camera': ('uint8', (22,)),
    'capture_offset_us': ('int32', (22,)), 'grid_hw': ('uint8', (22, 2)),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def save(path, obj):
    data = encode(obj)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing immutable plan or receipt differs: {path}')
        return
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.' + path.name, delete=False) as out:
        out.write(data)
        staged = Path(out.name)
    try:
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f'Conflicting object: {path}') from None
    finally:
        staged.unlink()


def check_root(path):
    if not path.resolve().is_relative_to(RUNTIME.resolve()):
        raise ValueError(f'Output must be within {RUNTIME}')


def identity(variant='release', *, verify_weights=False):
    if variant != 'release':
        from sft_contract import sft_identity
        return sft_identity(verify_weights=verify_weights)
    upstream = ALPA / 'public/manifests/Alpamayo2-Edge.json'
    manifest = read(upstream)
    files = {}
    for row in manifest['files']:
        name = row['path']
        if name.startswith('.') or name == 'README.md':
            continue
        file = RELEASE / name
        if file.stat().st_size != row['size']:
            raise ValueError(f'Unexpected checkpoint file size: {file}')
        sha = row['sha256']
        if sha is None or verify_weights:
            current = digest(file)
            if sha is not None and sha != current:
                raise ValueError(f'Checkpoint digest differs: {file}')
            sha = current
        files[name] = {'sha256': sha, 'bytes': row['size']}
    archive = ARCHIVE / 'CHECKPOINT.json'
    archive_sha = digest(archive)
    if archive_sha != '22f7378131dbe927273f42e5f00ea0078c4e102d68b93043e6e434fbd8c91dd4':
        raise ValueError('v023 archive identity differs')
    for name, sha in read(archive)['sha256'].items():
        if not name.startswith('policy/'):
            continue
        if digest(ARCHIVE / name) != sha:
            raise ValueError(f'v023 source digest differs: {name}')
    return dict(variant=variant, checkpoint=str(RELEASE), repo=manifest['repo'], revision=manifest['revision'],
                input_archive=str(ARCHIVE), input_sha256=archive_sha, checkpoint_files=files)


def plan(args):
    check_root(args.root)
    binding = identity(args.variant, verify_weights=args.verify_weights)
    global_tokens, global_indices = set(), set()
    for split in args.splits:
        source = ORIGINAL / split
        origin = read(source / 'plan.json')
        want = args.limit if args.limit is not None else SPLITS[split]
        if origin['count'] != SPLITS[split] or not 0 < want <= origin['count']:
            raise ValueError(f'Unexpected cohort size: {split}')
        rows = []
        consumed = []
        for info in origin['chunks']:
            source_path = source / f"{info['name']}.json"
            if digest(source_path) != info['sha256']:
                raise ValueError(f'Source manifest differs: {source_path}')
            chunk = read(source_path)
            if len(chunk) != info['count']:
                raise ValueError(f'Source chunk count differs: {source_path}')
            consumed.append(info['sha256'])
            for row in chunk[:want - len(rows)]:
                token, index = row['token'], row['index']
                if token in global_tokens or index in global_indices or len(token) != 16 or row['frame_index'] < 3:
                    raise ValueError(f'Duplicate or invalid NAVSIM input locator: {row}')
                global_tokens.add(token)
                global_indices.add(index)
                rows.append({k: row[k] for k in KEYS})
            if len(rows) == want:
                break
        if len(rows) != want:
            raise ValueError(f'Truncated source cohort: {split}')
        root = args.root / split
        priority_file = args.priority_root / f'{split}.json' if args.priority_root is not None else None
        priority_count = 0
        priority_sha = None
        if priority_file is not None and priority_file.exists():
            selected = read(priority_file)
            expected = {'TRAIN': 8192, 'TUNE': 2048}[split]
            if len(selected) != expected or len(set(selected)) != expected:
                raise ValueError(f'Expected {expected} unique priority tokens: {priority_file}')
            by_token = {r['token']: r for r in rows}
            if not set(selected).issubset(by_token):
                raise ValueError(f'Priority tokens are outside the bound {split} split')
            selected_set = set(selected)
            rows = [by_token[t] for t in selected] + [r for r in rows if r['token'] not in selected_set]
            priority_count = expected
            priority_sha = digest(priority_file)
            if args.gate_limit:
                rows = [rows[i] for i in np.linspace(0, priority_count - 1, args.gate_limit, dtype=int)]
                want = priority_count = len(rows)
                if len({row['raw_path'] for row in rows}) < 16:
                    raise ValueError(f'Gate should cover at least 16 real scene logs: {split}')
        root.mkdir(parents=True, exist_ok=True)
        chunks = []
        boundaries = sorted({0, priority_count, want})
        groups = [rows[n:min(n + args.chunk_size, end)]
                  for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)
                  for n in range(start, end, args.chunk_size)]
        seen = 0
        for batch in groups:
            chunk = root / f'chunk{len(chunks):05d}.json'
            save(chunk, batch)
            chunks.append(dict(name=chunk.stem, count=len(batch), sha256=digest(chunk), priority=seen < priority_count))
            seen += len(batch)
        source_files = {'model.py': digest(HERE / 'model.py')}
        if args.variant != 'release':
            source_files.update({name: digest(HERE / name) for name in ('sft.py', 'sft_contract.py')})
        data = dict(format=FORMAT, split=split, count=want, chunks=chunks, feature_shape=[132, 2048],
                    priority=dict(count=priority_count, file=str(priority_file) if priority_sha else None,
                                  sha256=priority_sha),
                    checkpoint=binding, source_files=source_files, dtype='bfloat16',
                    source_cohort=dict(path=str(source), sha256=digest(source / 'plan.json'), chunks=consumed),
                    specification={k: [dtype, list(shape)] for k, (dtype, shape) in SPECS.items()})
        save(root / 'plan.json', data)
        print(f'{split}: {want} scenes, {len(chunks)} chunks, {digest(root / "plan.json")}', flush=True)


def plan_binding(path):
    info = read(path)
    if info['format'] != FORMAT or any(digest(HERE / file) != sha for file, sha in info['source_files'].items()):
        raise ValueError(f'Source code does not match the frozen plan: {path}')
    return info


def chunk_rows(plan_path, chunk):
    p = plan_path.parent / f"{chunk['name']}.json"
    if digest(p) != chunk['sha256']:
        raise ValueError(f'Changed input manifest: {p}')
    rows = read(p)
    if len(rows) != chunk['count']:
        raise ValueError(f'Changed scene count: {p}')
    return rows


def verify_chunk(folder, rows, input_sha, plan_sha):
    receipt = read(folder / 'complete.json')
    if receipt['plan_sha256'] != plan_sha or receipt['rows_sha256'] != input_sha or receipt['count'] != len(rows):
        raise ValueError(f'Wrong chunk identity or scene count: {folder}')
    for key, (dtype, shape) in SPECS.items():
        p = folder / f'{key}.npy'
        if digest(p) != receipt['files'][key]:
            raise ValueError(f'Corrupt chunk file: {p}')
        array = np.load(p, mmap_mode='r', allow_pickle=False)
        if array.shape != (len(rows), *shape) or array.dtype != np.dtype(dtype):
            raise ValueError(f'Invalid chunk layout: {p}')
        if key == 'token':
            np.testing.assert_array_equal(array, [r[key].encode() for r in rows])
        if key == 'index':
            np.testing.assert_array_equal(array, [r[key] for r in rows])
        if key == 'camera' and not (array == FRAME_ORDER).all():
            raise ValueError(f'Camera ordering differs: {p}')
        if key == 'capture_offset_us' and ((array[:, -1] != 0).any() or (array > 0).any()):
            raise ValueError(f'Invalid causal capture times: {p}')
        if key in ('z', 'query') and ((array & 0x7f80) == 0x7f80).any():
            raise ValueError(f'Nonfinite BF16 representation: {p}')
    return receipt


def run(args):
    import torch
    from model import EdgeFeatures

    check_root(args.output)
    torch.set_num_threads(1)
    if args.ranks <= 0 or not 0 <= args.rank < args.ranks or args.max_chunks is not None and args.max_chunks <= 0:
        raise ValueError('Invalid rank or chunk limit')
    plans = {key: args.plans / key / 'plan.json' for key in args.splits}
    infos = {key: plan_binding(path) for key, path in plans.items()}
    plan_sha = {key: digest(path) for key, path in plans.items()}
    variant, = {p['checkpoint']['variant'] for p in infos.values()}
    binding = identity(variant)
    if any(info['checkpoint'] != binding for info in infos.values()):
        raise ValueError('Checkpoint or input adapter differs from the frozen plan')
    jobs = [(key, c) for priority in (True, False) for key, info in infos.items()
            for c in info['chunks'] if bool(c.get('priority')) == priority]
    worker = None
    completed = skipped = scenes = 0
    start = monotonic()
    for key, chunk in jobs[args.rank::args.ranks]:
        rows = chunk_rows(plans[key], chunk)
        root = args.output / key
        root.mkdir(parents=True, exist_ok=True)
        target = root / chunk['name']
        with (root / f".{chunk['name']}.lock").open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                verify_chunk(target, rows, chunk['sha256'], plan_sha[key])
                skipped += 1
                continue
            if worker is None:
                if variant == 'release':
                    worker = EdgeFeatures()
                else:
                    from sft import SFTFeatures
                    worker = SFTFeatures()
                print(f'Model ready in {monotonic() - start:.3f}s', flush=True)
            stage = monotonic()
            began_at = time()
            cpu_start = process_time()
            cuda = torch.cuda.get_device_properties(0)
            values = {k: np.empty((len(rows), *shape), dtype=dtype) for k, (dtype, shape) in SPECS.items()}
            wait_s = forward_s = 0.
            first = None
            with ThreadPoolExecutor(max_workers=1) as prefetch:
                next_sample = prefetch.submit(worker.prepare, rows[0])
                for i, row in enumerate(rows):
                    values['token'][i] = row['token'].encode()
                    values['index'][i] = row['index']
                    moment = monotonic()
                    sample = next_sample.result()
                    wait_s += monotonic() - moment
                    if i + 1 < len(rows):
                        next_sample = prefetch.submit(worker.prepare, rows[i + 1])
                    moment = monotonic()
                    result = worker.forward(sample, check_causal=args.check_causal and scenes == 0 and i == 0)
                    forward_s += monotonic() - moment
                    for k, data in result.items():
                        values[k][i] = data
                    if first is None:
                        first = monotonic()
            temporary = Path(tempfile.mkdtemp(dir=root, prefix=f".{chunk['name']}-"))
            try:
                hashes = {}
                for k, array in values.items():
                    dest = temporary / f'{k}.npy'
                    np.save(dest, array, allow_pickle=False)
                    hashes[k] = digest(dest)
                receipt = dict(count=len(rows), plan_sha256=plan_sha[key], rows_sha256=chunk['sha256'],
                               files=hashes, device_uuid=str(cuda.uuid), device_name=cuda.name,
                               elapsed_s=monotonic() - stage, first_s=first - stage,
                               input_wait_s=wait_s, forward_s=forward_s,
                               started_unix_s=began_at, finished_unix_s=time(), cpu_s=process_time() - cpu_start,
                               max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                               max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
                save(temporary / 'complete.json', receipt)
                temporary.rename(target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
            completed += 1
            scenes += len(rows)
            print(f"{key}/{chunk['name']}: {len(rows)} scenes in {receipt['elapsed_s']:.3f}s", flush=True)
            if completed == args.max_chunks:
                break
    print(json.dumps(dict(scenes=scenes, written=completed, skipped=skipped, elapsed_s=monotonic() - start)), flush=True)


def verify(args):
    check_root(args.output)
    all_tokens = set()
    for key in args.splits:
        p = args.plans / key / 'plan.json'
        info = plan_binding(p)
        sha = digest(p)
        devices, verified = set(), []
        for chunk in info['chunks']:
            rows = chunk_rows(p, chunk)
            for row in rows:
                if row['token'] in all_tokens:
                    raise ValueError(f"Duplicate token in cohort: {row['token']}")
                all_tokens.add(row['token'])
            target = args.output / key / chunk['name']
            receipt = verify_chunk(target, rows, chunk['sha256'], sha)
            verified.append(dict(name=chunk['name'], count=receipt['count'], sha256=digest(target / 'complete.json')))
            devices.add(receipt['device_uuid'])
        count = sum(c['count'] for c in verified)
        if count != info['count']:
            raise ValueError(f'Chunk counts differ from plan: {key}')
        if args.devices is not None and len(devices) != args.devices:
            raise ValueError(f'Expected {args.devices} physical devices, observed {len(devices)}: {key}')
        save(args.output / key / 'complete.json', dict(format=FORMAT, plan_sha256=sha, chunks=verified,
                                                     count=count, devices=sorted(devices)))
        print(f'{key}: verified {count} scenes on {len(devices)} physical device(s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('plan')
    make.add_argument('root', type=Path)
    make.add_argument('--limit', type=int)
    make.add_argument('--chunk-size', default=64, type=int)
    make.add_argument('--variant', choices=('release', 'sft-g2-e004'), default='release')
    make.add_argument('--verify-weights', action='store_true')
    make.add_argument('--priority-root', type=Path)
    make.add_argument('--gate-limit', type=int, help='Evenly sample this many from each chosen priority panel')
    execute = sub.add_parser('run')
    check = sub.add_parser('verify')
    for command in (execute, check):
        command.add_argument('plans', type=Path)
        command.add_argument('output', type=Path)
    execute.add_argument('--rank', type=int, default=0)
    execute.add_argument('--ranks', type=int, default=1)
    execute.add_argument('--max-chunks', type=int)
    execute.add_argument('--check-causal', action='store_true')
    check.add_argument('--devices', type=int)
    for command in (make, execute, check):
        command.add_argument('--splits', nargs='+', choices=list(SPLITS), default=list(SPLITS))
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)):
        parser.error('Choose distinct splits')
    if args.command == 'plan' and args.chunk_size <= 0:
        parser.error('Chunk size must be positive')
    if args.command == 'plan' and args.priority_root and args.limit:
        parser.error('Use --gate-limit for a subset of an input priority panel')
    if args.command == 'plan' and args.gate_limit and (
        args.priority_root is None or not set(args.splits) <= {'TRAIN', 'TUNE'} or not 1 <= args.gate_limit <= 2048
    ):
        parser.error('Gate requires TRAIN/TUNE priority panels and 1–2048 cases per split')
    {'plan': plan, 'run': run, 'verify': verify}[args.command](args)


if __name__ == '__main__':
    main()
