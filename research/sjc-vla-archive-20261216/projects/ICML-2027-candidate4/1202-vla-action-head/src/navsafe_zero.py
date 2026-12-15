"""Audit, freeze, and evaluate the current official NavSafe-∞ release."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
from statistics import stdev
import subprocess
import sys
import time
from uuid import uuid4


TASK = Path(__file__).resolve().parents[1]
UPSTREAM = TASK / 'runtime/navsafe_v020'
DATA = Path('/mnt/data/NavSafe')
SENIOR = Path('/mnt/zhangt_workspace/project/1127-navsafe-repair-evaluation')
INVENTORY = SENIOR / 'official_download_inventory.json'
SOURCE_COMMIT = '64f2a772c9b73bb3be3c7220b5bfadb3f8f3af9b'
DATA_REVISION = '6d9abd26e1d2e35e363d8d0d539984908e000d1a'
IL = Path('/mnt/workspace/Alpamayo/1121-first-baselines/work/recogdrive/models/IL.ckpt')
VLM = Path('/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B')
RENDERER = 'nvcr.io/nvidia/nre/nre-ga:26.04'
SEEDS = (0, 1, 1024)
ARMS = {'native-il': 'c4_native_il', 'direct': 'c4_direct_actor'}
PROTOCOL = {'benchmark': 'NavSafe-∞ v0.2.0', 'code_commit': SOURCE_COMMIT, 'dataset_revision': DATA_REVISION,
            'seeds': SEEDS, 'backend': 'nurec_grpc', 'renderer': RENDERER, 'harmonizer': 'nontemporal',
            'traffic_mode': 'semi_reactive_or_upstream_recipe', 'warmup_frames': 8, 'sim_dt_s': 0.1,
            'replan_frames': 5, 'budget_s': 120, 'scored_frames': 1200, 'camera_scale': 1,
            'camera_rig': 'recon', 'vehicle_insert_class': 'VEHICLE', 'execution': 'controller',
            'controller': 'lqr', 'terminate_on_collision': True, 'recipe_variant': 'e_plus'}


def read(path):
    return json.loads(Path(path).read_bytes())


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def ref(path):
    path = path.resolve(strict=True)
    return {'path': str(path), 'size': path.stat().st_size, 'sha256': digest(path)}


def checked_ref(root, name):
    path = root / name
    return ref(path) if path.is_file() else None


def protocol_source(root):
    if (root / '.git').exists():
        head = subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip()
        changed = subprocess.check_output(['git', '-C', root, 'status', '--porcelain', '--', 'navsafe'], text=True)
        if head != SOURCE_COMMIT or changed:
            raise ValueError('Use a clean checkout or the audited source archive of the v0.2.0 commit')
    sys.path.insert(0, str(root))
    import navsafe
    if not Path(navsafe.__file__).resolve().is_relative_to(root.resolve()):
        raise ValueError('Unexpected NavSafe module provenance')
    return {str(path.relative_to(root)): digest(path) for path in sorted((root / 'navsafe').rglob('*'))
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'}


def inventory(args):
    start = time.perf_counter()
    args.upstream = args.upstream.resolve(strict=True)
    args.data = args.data.resolve(strict=True)
    source = protocol_source(args.upstream)
    from navsafe.benchmark.editing.autoselect import resolve_recipe
    from navsafe.benchmark.eval.bundle import handoff_for_bundle

    manifest = read(args.inventory)
    if manifest['repo'] != 'c13752hz/NavSafe' or manifest['revision'] != DATA_REVISION:
        raise ValueError('Wrong publisher repository or data revision')
    paths, absent, mismatches = set(), [], []
    for row in manifest['files']:
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts or rel in paths:
            raise ValueError(f'Invalid publisher path: {rel}')
        paths.add(rel)
        actual = args.data / rel
        if not actual.is_file():
            absent.append(str(rel))
        elif actual.stat().st_size != int(row['size']):
            mismatches.append(str(rel))
    total = sum(int(row['size']) for row in manifest['files'])
    if total != manifest['total_bytes']:
        raise ValueError('Publisher inventory total differs')
    tokens = sorted(path.name for path in (args.data / 'full_test').iterdir() if path.is_dir())
    expected = sorted(path.parts[1] for path in paths if len(path.parts) == 3 and
                      path.parts[0] == 'full_test' and path.name == 'manifest.json')
    if tokens != expected or len(tokens) != 280 or absent or mismatches:
        raise ValueError(f'Publisher coverage mismatch. Missing files {absent[:20]}, wrong sizes {mismatches[:20]}, '
                         f'local {len(tokens)} official {len(expected)}')
    scenarios = []
    for token in tokens:
        directory = args.data / 'full_test' / token
        published = read(directory / 'manifest.json')
        [subclip] = published['subclips']
        if (published['token'] != token or subclip['scene_id'] != token or not published['arrow']['present']
                or not published['reconstruction'].startswith('navsafe280-20s-colmap@nre-ga26.04')):
            raise ValueError(f'Wrong one-window reconstruction or Arrow metadata for {token}')
        if (directory / f'{token}.usdz.sha256').read_text().split()[0] != published['usdz_sha256']:
            raise ValueError(f'Conflicting publisher USDZ checksums for {token}')
        recipe = resolve_recipe(directory / 'arrow')
        [event_type] = published['scenario_meta']['taxonomy_leaves']
        scenarios.append({'token': token, 'event_type': event_type, 'edited': recipe.edited,
                          'manifest_says_edited': recipe.manifest_claim, 'recipe_reason': recipe.reason,
                          'recipe': ref(recipe.path) if recipe.path else None,
                          'manifest_sha256': digest(directory / 'manifest.json'),
                          'usdz_sha256_published': published['usdz_sha256'], 'handoff': handoff_for_bundle(directory),
                          'arrow_frames': published['arrow']['frames']})
    types = Counter(row['event_type'] for row in scenarios)
    if len(types) != 28 or set(types.values()) != {10}:
        raise ValueError(f'Unexpected publisher taxonomy counts: {types}')
    result = {'schema': 1, 'protocol': PROTOCOL, 'data_root': str(args.data), 'source_root': str(args.upstream),
              'source_files_sha256': source, 'inventory': ref(args.inventory), 'files_size_checked': len(paths),
              'bytes_size_checked': total, 'usdz_bytes_hashed': False, 'types': types,
              'edited_count': sum(row['edited'] for row in scenarios), 'scenarios': scenarios,
              'duration_wall_s': round(time.perf_counter() - start, 3)}
    store(args.output, result)
    print(f'{len(tokens)} scenarios, {len(types)} event types, {result["edited_count"]} edited, {len(paths)} files')


def freeze(args):
    assets = read(args.assets)
    if assets['protocol']['code_commit'] != SOURCE_COMMIT or assets['protocol']['dataset_revision'] != DATA_REVISION:
        raise ValueError('Unsupported assets receipt')
    if args.width not in (384, 1536):
        raise ValueError('Unsupported features width')
    label = args.label
    if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.' for c in label):
        raise ValueError('Use a safe immutable model label')
    if not args.checkpoint.resolve().is_relative_to(TASK / 'runs'):
        raise ValueError('Use a frozen checkpoint from this project')
    if args.output.exists():
        raise FileExistsError(args.output)
    module = 'continuous_policy' if args.width == 1536 else 'policy'
    local = ['navsafe_zero.py', 'navsafe_adapter.py', 'navsafe_worker.py', f'{module}.py', 'features_online.py']
    if args.width == 1536:
        local.extend(('raw_vlm.py', 'continuous.py', 'direct_actor.py'))
    models = {'native-il': ref(IL), 'direct': ref(args.checkpoint)}
    store(args.output, {'schema': 1, 'label': label, 'purpose': args.purpose, 'assets': ref(args.assets),
                        'models': models, 'vlm': {'path': str(VLM.resolve()),
                                                  'weights': ref(VLM / 'model.safetensors'),
                                                  'config': ref(VLM / 'config.json')},
                        'width': args.width, 'policy_module': module,
                        'local_source': [ref(TASK / 'src' / name) for name in local]})


def runtime_status(args):
    docker = shutil.which('docker')
    images = []
    if docker:
        proc = subprocess.run([docker, 'image', 'ls', '--format', '{{.Repository}}:{{.Tag}}'], capture_output=True, text=True)
        if proc.returncode == 0:
            images = [line for line in proc.stdout.splitlines() if 'nre-ga' in line or 'isaac' in line]
    port_open = False
    if args.renderer_host:
        try:
            with socket.create_connection((args.renderer_host, args.renderer_port), timeout=2):
                port_open = True
        except OSError:
            pass
    return {'nvidia_devices': sorted(str(path) for path in Path('/dev').glob('nvidia[0-9]*')),
            'ppu_devices': sorted(str(path) for path in Path('/dev').glob('alixpu_ppu*')),
            'official_relevant_images': images, 'renderer_tcp_available': port_open,
            'local_harmonizer': checked_ref(SENIOR / 'models/harmonizer', 'harmonizer_nontemporal.pt'),
            'experimental_source_present': (SENIOR / 'NavSafe-infty/navsafe/render/ppu_experimental.py').is_file(),
            'experimental_hardcoded_source_root_present': Path('/mnt/workspace/project/1127-navsafe-repair-evaluation').is_dir()}


def doctor(args):
    status = runtime_status(args)
    from importlib.util import find_spec

    status['python'] = sys.version.split()[0]
    status['imports_found'] = {name: find_spec(name) is not None for name in ('py123d', 'torch', 'isaacsim', 'isaaclab')}
    status['renderer_host_supplied'] = bool(args.renderer_host)
    status['verified_backend'] = False
    store(args.output, status)


def renderer_receipt(args):
    assets = read(args.assets)
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', args.image_digest):
        raise ValueError('Use the actual registry image digest from image inspection')
    lines = args.startup_log.read_text().splitlines()
    scene_lines = [line for line in lines if 'Available scenes' in line]
    if not scene_lines or not any('Serving on' in line for line in lines):
        raise ValueError('Official startup log must declare the scene registry and live listener')
    expected = {row['token'] for row in assets['scenarios']}
    declared = set(re.findall(r'(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])', scene_lines[-1]))
    if declared != expected:
        raise ValueError(f'Renderer registry differs from frozen 280 scenes: {len(declared)} found')
    with socket.create_connection((args.renderer_host, args.renderer_port), timeout=3):
        pass
    store(args.output, {'image': RENDERER, 'image_digest': args.image_digest, 'enable_editing_actors': True,
                        'harmonizer': 'nontemporal', 'rig': 'recon', 'host': args.renderer_host,
                        'port': args.renderer_port, 'scene_ids': sorted(declared), 'startup_log': ref(args.startup_log)})


def load_frozen(path):
    frozen = read(path)
    references = [frozen['assets'], *frozen['models'].values(), frozen['vlm']['config'], *frozen['local_source']]
    for item in references:
        if ref(Path(item['path'])) != item:
            raise ValueError(f'Frozen input changed: {item["path"]}')
    if ref(Path(frozen['vlm']['weights']['path'])) != frozen['vlm']['weights']:
        raise ValueError('Frozen VLM weights changed')
    return frozen, read(frozen['assets']['path'])


def trace_summary(directory):
    trace_path = directory / 'action-trace.jsonl'
    trace = [json.loads(line) for line in trace_path.read_text().splitlines()]
    plans = read(directory / 'plan_records.json')['predictions']
    accepted = [row for row in plans if not row['is_warmup'] and row.get('selected_ego') is not None]
    if not trace or not accepted:
        raise ValueError('Engine did not accept a post-warmup plan')
    if any(len(row['selected_ego']) != 8 for row in accepted):
        raise ValueError('Engine plan count disagrees with the 8-waypoint contract')
    if accepted[0]['frame'] not in {row['frame'] for row in trace}:
        raise ValueError('First accepted plan missing from the observation trace')
    first = next(row for row in trace if row['frame'] == accepted[0]['frame'])
    return {'first_accepted': first, 'accepted_plans': len(accepted), 'action_trace_sha256': digest(trace_path),
            'plan_records_sha256': digest(directory / 'plan_records.json')}


def run_pair(args):
    frozen, assets = load_frozen(args.freeze)
    args.output = args.output.resolve()
    args.eval_python = args.eval_python.absolute()
    args.actor_python = args.actor_python.absolute()
    args.il_python = args.il_python.absolute()
    expected_purpose = 'technical' if args.smoke else 'formal'
    if frozen['purpose'] != expected_purpose:
        raise ValueError('Frozen purpose must match this execution')
    src = Path(assets['source_root'])
    if protocol_source(src) != assets['source_files_sha256']:
        raise ValueError('Pinned author source no longer matches asset receipt')
    if not args.renderer_host or not args.renderer_receipt:
        raise ValueError('An official NRE 26.04 renderer lane and its immutable startup receipt are required')
    render = read(args.renderer_receipt)
    if any(render.get(key) != value for key, value in {'image': RENDERER, 'enable_editing_actors': True,
            'harmonizer': 'nontemporal', 'rig': 'recon', 'host': args.renderer_host, 'port': args.renderer_port}.items()):
        raise ValueError('Renderer receipt mismatches official lane specification')
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', render.get('image_digest', '')) or set(render.get('scene_ids', [])) != {
            row['token'] for row in assets['scenarios']}:
        raise ValueError('Renderer digest and full scene registry are required')
    with socket.create_connection((args.renderer_host, args.renderer_port), timeout=3):
        pass
    cases = assets['scenarios']
    if args.smoke:
        cases = [next(row for row in cases if row['edited'] == want) for want in (False, True)]
    ids = [(row, seed) for row, seed in product(cases, SEEDS[:1] if args.smoke else SEEDS)]
    if not 0 <= args.lane < args.lanes:
        raise ValueError('Invalid lane index')
    recipe_path = src / 'navsafe/benchmark/recipes/benchmark'
    root = Path(assets['data_root'])
    args.output.mkdir(parents=True, exist_ok=True)
    freeze_sha = digest(args.freeze)
    for row, seed in ids[args.lane::args.lanes]:
        pair = args.output / str(seed) / row['token']
        if (pair / 'pair.json').exists():
            if read(pair / 'pair.json')['freeze_sha256'] != freeze_sha:
                raise ValueError(f'Conflicting previous pair: {pair}')
            continue
        directory = root / 'full_test' / row['token']
        if digest(directory / 'manifest.json') != row['manifest_sha256']:
            raise ValueError('Scenario manifest changed after freezing')
        shared = {'NAVSAFE_DATA_ROOT': str(root), 'NUREC_GRPC_HANDOFF': row['handoff'],
                  'NUREC_GRPC_HOST': args.renderer_host, 'NUREC_GRPC_PORT': str(args.renderer_port),
                  'NUREC_GRPC_GROUND_MAP': str(directory / 'ground'), 'NUREC_GRPC_CAM_RIG': 'recon',
                  'NUREC_GRPC_INSERT_CLASS': 'VEHICLE', 'NUREC_GRPC_TIMEOUT_S': '600',
                  'NAVSAFE_NO_CAM_MAP_LINES': '1', 'NAVSAFE_NO_OVERLAY': '0',
                  'NAVSAFE_RECOGDRIVE_VLM': frozen['vlm']['path'],
                  'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                  'PYTHONPATH': str(src), 'PY123D_RECENTER': '1', 'C4_NAVSAFE_SEED': str(seed),
                  'C4_NAVSAFE_FEATURE_WIDTH': str(frozen['width']),
                  'C4_NAVSAFE_POLICY_MODULE': frozen['policy_module'], 'C4_NAVSAFE_ACTOR_DEVICE': 'cuda:0'}
        if row['token'] == '5d12ad55fdd858e1':
            shared['NAVSAFE_INSERT_CLASS_PER_SCENE'] = '1'
        pair_results = {}
        # The renderer lane is used sequentially; edit restoration happens within the author evaluator.
        for arm in ARMS:
            arm_root = pair / arm
            if arm_root.exists():
                if not args.resume_incomplete:
                    raise FileExistsError(f'For an interrupted attempt, pass --resume-incomplete: {arm_root}')
                arm_root.rename(pair / f'{arm}.interrupted.{uuid4().hex}')
            arm_root.mkdir(parents=True)
            scratch = arm_root / 'cache'
            scratch.mkdir()
            command = [str(args.eval_python), '-u', '-B', str(TASK / 'src/navsafe_adapter.py'),
                       '--py123d-data-root', str(directory / 'arrow'), '--py123d-scene-index', '0',
                       '--render-backend', 'nurec_grpc', '--model-type', ARMS[arm], '--checkpoint', frozen['models'][arm]['path'],
                       '--traffic-mode', 'semi_reactive', '--execution-mode', 'controller', '--controller', 'lqr',
                       '--ego-replay-frames', '8', '--replan-rate', '5', '--sim-dt', '0.1',
                       '--eval-seed', str(seed), '--route-time-limit-s', '120', '--eval-frames', '24' if args.smoke else '1200',
                       '--terminate-on-collision', '--camera-resolution-scale', '1.0', '--recipe-dir', str(recipe_path),
                       '--recipe-variant', 'e_plus', '--output-dir', str(arm_root)]
            if args.smoke:
                command.append('--no-navsafe-metrics')
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(('NAVSAFE_', 'NUREC_', 'C4_NAVSAFE_', 'PY123D_'))}
            env.update(shared, TMPDIR=str(scratch), XDG_CACHE_HOME=str(scratch),
                       NAVSAFE_VLA_PYTHON=str(args.il_python if arm == 'native-il' else args.actor_python),
                       C4_NAVSAFE_WORKER_CACHE=str(scratch / 'worker'), C4_NAVSAFE_ACTION_TRACE=str(arm_root / 'action-trace.jsonl'))
            start = time.perf_counter()
            with (arm_root / 'engine.log').open('xb') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=src,
                               timeout=args.timeout, check=True)
            if args.smoke and (arm_root / 'navsafe_metrics.json').exists():
                raise ValueError('Unexpected scored technical episode')
            pair_results[arm] = {**trace_summary(arm_root), 'wall_s': time.perf_counter() - start}
        both = [pair_results[arm]['first_accepted'] for arm in ARMS]
        shared_input = ('frame', 'observation_sha256', 'ego_anchor_world', 'rgb_shape')
        if any(both[0][key] != both[1][key] for key in shared_input):
            raise ValueError(f'Paired first observations differ: {pair}')
        store(pair / 'pair.json', {'token': row['token'], 'seed': seed, 'event_type': row['event_type'],
                                   'freeze_sha256': freeze_sha, 'renderer': ref(args.renderer_receipt),
                                   'technical_only': args.smoke, 'arms': pair_results})


def aggregate(args):
    frozen, assets = load_frozen(args.freeze)
    if frozen['purpose'] != 'formal':
        raise ValueError('Technical fixtures have no official score')
    expected = {(row['token'], seed) for row, seed in product(assets['scenarios'], SEEDS)}
    actual, missing, excluded = set(), [], []
    metrics = {arm: {seed: [] for seed in SEEDS} for arm in ARMS}
    freeze_sha = digest(args.freeze)
    for token, seed in sorted(expected):
        directory = args.output_dir / str(seed) / token
        try:
            pair = read(directory / 'pair.json')
        except FileNotFoundError:
            missing.append([token, seed])
            continue
        if (pair['token'], pair['seed']) != (token, seed) or pair['technical_only'] or pair['freeze_sha256'] != freeze_sha:
            raise ValueError(f'Wrong paired execution receipt: {directory}')
        for arm in ARMS:
            try:
                release = read(directory / arm / 'navsafe_metrics.json')
            except FileNotFoundError:
                excluded.append([token, seed, arm, 'missing_metric_artifact', None])
                continue
            if release['status'] != 'scored':
                excluded.append([token, seed, arm, release['status'], release['termination']['reason']])
                continue
            ds = release['metrics']['driving_score']
            if not isinstance(ds, (int, float)) or not math.isfinite(ds) or not 0 <= ds <= 100:
                raise ValueError(f'Invalid release Driving Score: {directory / arm}')
            metrics[arm][seed].append(ds)
        actual.add((token, seed))
    result = {'protocol': assets['protocol'], 'freeze': ref(args.freeze), 'expected_pairs': len(expected),
              'complete_pair_receipts': len(actual), 'missing_pairs': missing, 'excluded_episodes': excluded}
    if missing or excluded:
        store(args.report, result)
        raise SystemExit('Incomplete native evaluation; report contains the missing and excluded denominator')
    averages = {arm: {seed: math.fsum(values) / len(values) for seed, values in cells.items()}
                for arm, cells in metrics.items()}
    overall = {arm: math.fsum(values.values()) / len(SEEDS) for arm, values in averages.items()}
    delta = overall['direct'] - overall['native-il']
    result.update(driving_score_per_seed=averages, driving_score=overall, paired_delta=delta,
                  driving_score_seed_std={arm: stdev(values.values()) for arm, values in averages.items()},
                  registered_target_met=overall['direct'] > 50 and delta >= 3)
    store(args.report, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    audit = commands.add_parser('assets')
    audit.add_argument('--upstream', default=UPSTREAM, type=Path)
    audit.add_argument('--data', default=DATA, type=Path)
    audit.add_argument('--inventory', default=INVENTORY, type=Path)
    audit.add_argument('--output', required=True, type=Path)
    prereq = commands.add_parser('doctor')
    prereq.add_argument('--renderer-host')
    prereq.add_argument('--renderer-port', type=int, default=8080)
    prereq.add_argument('--output', required=True, type=Path)
    renderer = commands.add_parser('renderer-receipt')
    renderer.add_argument('--assets', required=True, type=Path)
    renderer.add_argument('--startup-log', required=True, type=Path)
    renderer.add_argument('--image-digest', required=True)
    renderer.add_argument('--renderer-host', required=True)
    renderer.add_argument('--renderer-port', type=int, default=8080)
    renderer.add_argument('--output', required=True, type=Path)
    lock = commands.add_parser('freeze')
    lock.add_argument('--assets', required=True, type=Path)
    lock.add_argument('--checkpoint', required=True, type=Path)
    lock.add_argument('--label', required=True)
    lock.add_argument('--purpose', default='formal', choices=('formal', 'technical'))
    lock.add_argument('--width', default=1536, type=int)
    lock.add_argument('--output', required=True, type=Path)
    run = commands.add_parser('run')
    run.add_argument('--freeze', required=True, type=Path)
    run.add_argument('--eval-python', required=True, type=Path)
    run.add_argument('--actor-python', required=True, type=Path)
    run.add_argument('--il-python', required=True, type=Path)
    run.add_argument('--renderer-host', required=True)
    run.add_argument('--renderer-port', default=8080, type=int)
    run.add_argument('--renderer-receipt', required=True, type=Path)
    run.add_argument('--output', required=True, type=Path)
    run.add_argument('--smoke', action='store_true')
    run.add_argument('--resume-incomplete', action='store_true')
    run.add_argument('--lanes', type=int, default=1)
    run.add_argument('--lane', type=int, default=0)
    run.add_argument('--timeout', type=int, default=2700)
    score = commands.add_parser('aggregate')
    score.add_argument('--freeze', required=True, type=Path)
    score.add_argument('--output-dir', required=True, type=Path)
    score.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    {'assets': inventory, 'freeze': freeze, 'doctor': doctor, 'renderer-receipt': renderer_receipt,
     'run': run_pair, 'aggregate': aggregate}[args.command](args)


if __name__ == '__main__':
    main()
