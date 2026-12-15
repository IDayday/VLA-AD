"""Cross the released native observation with the already-qualified TRAIN-only v1 teacher."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import fcntl
import inspect
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import extra_teacher_students as front
from features_data import TASK
from qwen_isolated_final import read, sha, staged, store
from qwen_native_features import LAYOUT, MASK
from teacher_factorial_fit import execute


CONTRACT = TASK/'research/native-teacher-factorial.md'
CONTROLS = TASK/'research/native-teacher-imitation-controls.md'
LOCK = TASK/'records/native-teacher-factorial-lock.json'
RESOURCE = 'Qwen-Drive-native-3x4-static-or-DrivoR-v1-TRAIN-only'
RUNTIME = TASK/'runtime'
NATIVE = RUNTIME/'qwen_native_tiles_corpus/TRAIN'
NATIVE_PLAN = RUNTIME/'qwen_native_tiles_full_plan/TRAIN'
SOURCES = tuple(dict.fromkeys((*front.SOURCES, 'teacher_factorial.py', 'teacher_factorial_fit.py',
                               'qwen_native_features.py', 'qwen_native_corpus.py')))


def training_access():
    observed = set()
    def audit(event, args):
        if event != 'open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        file = Path(os.fsdecode(args[0])).absolute()
        if not file.is_relative_to(TASK) or file.suffix not in ('.json','.npz','.npy','.gz','.pt'):
            return
        parts = file.relative_to(TASK).parts
        if (any(s in ('TUNE','TEST','NAVHARD') for s in parts)
                or file.name.startswith(('TUNE.','TEST.','NAVHARD.','TUNE-','TEST-','NAVHARD-'))
                or file.name == 'tokens.npy' and any(p in ('dawam-v1-pack','drivesuprim-pack') for p in parts)):
            raise PermissionError(f'Unexpected split in the quarantined TRAIN-only procedure: {file}')
        observed.add(str(file))
    sys.addaudithook(audit)
    return observed


def paths(smoke):
    key = 'smoke' if smoke else 'full'
    return (RUNTIME/('extra_teacher_dsw_inputs' if smoke else 'extra_teacher_full_inputs')/'input-binding.json',
            RUNTIME/f'teacher_factorial_{key}_input', RUNTIME/f'teacher_factorial_{key}_students')


def locked():
    digest = sha(CONTRACT)
    if read(LOCK)['contract_sha256'] != digest:
        raise ValueError('Native teacher factorial contract has changed')
    source = inspect.getsource(front.execute)
    replacement = source.replace('"resource":EXTRA', '"resource":binding["resource"]')
    if source == replacement or ast.dump(ast.parse(replacement)) != ast.dump(ast.parse(inspect.getsource(execute))):
        raise ValueError('The optimizer must match the frozen front-only study apart from the resource label')
    return digest


def engineering_observations():
    from qwen_native import observation_reference
    from qwen_native_features import NativeFeatures

    if torch.cuda.device_count() != 1:
        raise ValueError('The small engineering extraction uses one assigned card')
    base = read(paths(True)[0])
    if base['profile'] != 'smoke' or base['rows'] != 6:
        raise ValueError('Use the six original TRAIN-only teacher observations')
    data = base['data']
    tokens = np.load(front.attached(data['token'], hash_bytes=True)).astype(str)
    indices = np.load(front.attached(data['index'], hash_bytes=True))
    matched = {}
    plan = read(NATIVE_PLAN/'plan.json')
    for chunk in plan['chunks']:
        path = NATIVE_PLAN/(chunk['name']+'.json')
        if sha(path) != chunk['sha256']:
            raise ValueError('Original TRAIN input block changed')
        for row in read(path):
            if row['token'] in tokens:
                if row['token'] in matched:
                    raise ValueError('Duplicate TRAIN scene in input plans')
                matched[row['token']] = row
        if len(matched) == len(tokens):
            break
    if set(matched) != set(tokens) or [matched[t]['index'] for t in tokens] != indices.tolist():
        raise ValueError('Native and front-only engineering inputs have different identities')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = RUNTIME/'teacher_factorial_observation_smoke'
    with staged(root) as temp:
        model = NativeFeatures(RUNTIME/'qwen_native_teacher_factorial_cache_smoke', 'cuda:0', observation_reference())
        outputs = [model.one(matched[t]) for t in tokens]
        for key in ('z', 'mask', 'aux', 'prompt_digest', 'grid'):
            np.save(temp/(key+'.npy'), np.stack([o[key] for o in outputs]), allow_pickle=False)
        np.save(temp/'token.npy', tokens, allow_pickle=False)
        np.save(temp/'index.npy', indices, allow_pickle=False)
        if not np.array_equal(np.load(temp/'aux.npy'), np.load(front.attached(data['aux'], hash_bytes=True))):
            raise ValueError('The ego observations differ across sensors')
        store(temp/'complete.json', {'split': 'TRAIN', 'rows': 6, 'shape': [64,2560], 'format': LAYOUT,
                                    'is_full': False, 'representation_sha256': sha(NATIVE_PLAN/'plan.json'),
                                    'files': {f.name: sha(f) for f in sorted(temp.glob('*.npy'))}})


def prepare(smoke):
    contract = locked()
    basepath, out, _ = paths(smoke)
    base = read(basepath)
    if (base['status'] != 'TRAIN_ONLY_INPUTS_BOUND' or base['profile'] != ('smoke' if smoke else 'full')
            or base['contract_sha256'] != sha(front.CONTRACT) or base['resource'] != front.EXTRA):
        raise ValueError('The factorial requires its registered front-side TRAIN-only source')
    if not smoke:
        qualified = read(TASK/'records/extra_teacher_train512_qualification.json')
        if base['qualification'] != qualified or qualified['qualified'] != ['v1'] or len(base['trials']) != 18:
            raise ValueError('The full v1-only teacher qualification changed')
    native_train = RUNTIME/'teacher_factorial_observation_smoke' if smoke else NATIVE
    native = read(native_train/'complete.json')
    if (native['split'], native['rows'], native['format'], native['is_full'], native['shape']) != (
            'TRAIN', base['rows'], LAYOUT, not smoke, [64,2560]):
        raise ValueError('Expected the registered native 12-image TRAIN observation corpus')
    if native['representation_sha256'] != sha(NATIVE_PLAN/'plan.json'):
        raise ValueError('Native input plan differs')
    arrays = dict(base['data'])
    common = ('token','index','aux') if smoke else ('token','index','aux','gt','partners','label_row')
    for key in common:
        a = np.load(front.attached(arrays[key], hash_bytes=True), mmap_mode='r', allow_pickle=False)
        b = np.load(native_train/(key+'.npy'), mmap_mode='r', allow_pickle=False)
        if key == 'token':
            a,b = a.astype(str), b.astype(str)
        if not np.array_equal(a,b):
            raise ValueError(f'Crossed students see different TRAIN {key}')
    for key in ('z','mask'):
        path = native_train/(key+'.npy')
        digest = sha(path)
        if digest != native['files'][path.name]:
            raise ValueError('Native observation bytes differ from the sealed extraction')
        arrays[key] = front.stamp_file(path, digest)
    mask = np.load(native_train/'mask.npy', mmap_mode='r')
    if mask.shape != (base['rows'],64) or not np.all(mask == MASK):
        raise ValueError('Native spatial padding or historic camera slots changed')
    front.attached(base['teachers']['v1']['plan'], hash_bytes=True)
    trials = [t for t in base['trials'] if t['teacher'] in ('v1','static')
              and (t['mode'] in ('rank','single') or t['mode'] == 'distill'
                   and (t['teacher'] == 'v1' or t['seed'] == 270781))]
    if len(trials) != (6 if smoke else 16):
        raise ValueError('Wrong factorial trial roster')
    result = dict(base, resource=RESOURCE, data=arrays, teachers={'v1':base['teachers']['v1']},
                  trials=trials, contract_sha256=contract, front_input_sha256=sha(basepath),
                  imitation_controls_sha256=sha(CONTROLS),
                  front_contract_sha256=sha(front.CONTRACT), native_training_sha256=sha(native_train/'complete.json'),
                  qwen_train_origin=native, public_deployment_nominee='v1-rank-s1',
                  sources={n:sha(TASK/'src'/n) for n in SOURCES})
    with staged(out) as stage:
        store(stage/'input-binding.json', result)
    print(result['profile'], len(trials), result['rows'], out, flush=True)


def bound(smoke):
    basepath, directory, output = paths(smoke)
    f = directory/'input-binding.json'
    result = read(f)
    if (result['resource'] != RESOURCE or result['contract_sha256'] != locked()
            or result['front_input_sha256'] != sha(basepath) or set(result['teachers']) != {'v1'}
            or result['imitation_controls_sha256'] != sha(CONTROLS)
            or result['sources'] != {n:sha(TASK/'src'/n) for n in SOURCES}):
        raise ValueError('Factorial training inputs or sources changed')
    return f, result, output


def train(args):
    f, cfg, output = bound(args.smoke)
    trial, = [t for t in cfg['trials'] if t['name'] == args.trial]
    if args.gate_rank is not None:
        if not args.smoke or args.gate_rank not in range(16):
            raise ValueError('Only the 16-card engineering parity run uses a separate lane output')
        output = RUNTIME/'teacher_factorial_16gate'/f'lane-{args.gate_rank:02}'
    out = output/trial['name']
    out.mkdir(parents=True, exist_ok=True)
    if args.stop_after is not None and not args.smoke:
        raise ValueError('All formal students use their final fixed step')
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, f, cfg, trial, cfg['settings'], torch.device(args.device), out)


def verify(smoke):
    manifest, base, root = bound(smoke)
    same = {}
    checkpoints = {}
    for trial in base['trials']:
        d = read(root/trial['name']/'complete.json')
        i = d['identity']
        if (d['status'] != 'TRAIN_ONLY_FINAL_FROZEN' or i['resource'] != RESOURCE or i['trial'] != trial
                or d['step'] != base['settings']['steps'] or i['input_binding_sha256'] != sha(manifest)
                or d['checkpoint_sha256'] != sha(root/trial['name']/'weights.pt')
                or i['teacher'] != base['teachers'].get(trial['teacher']) or not d['no_development_or_test_inputs']):
            raise ValueError('Invalid frozen native-teacher run')
        signature = [d[k] for k in ('first_exposure_sha256','full_exposure_sha256_chain',
                                     'initial_seed_state_sha256','scene_exposures')]
        seed = str(trial['seed'])
        if signature != same.setdefault(seed, signature):
            raise ValueError('Scene/action exposure or initialization differs within the factorial')
        checkpoints[trial['name']] = d['checkpoint_sha256']
    result = {'resource': RESOURCE, 'binding_sha256':sha(manifest), 'seed_signatures':same,
              'checkpoints':checkpoints, 'representative_seed':270781, 'TUNE_opened':False}
    dest = root/'matched-exposure.json'
    if dest.exists():
        if read(dest) != result:
            raise ValueError('Previous final student set differs')
    else:
        store(dest, result)


def grid(args):
    _, cfg, root = bound(args.smoke)
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if devices == ['']:
        devices = list(map(str, range(torch.cuda.device_count())))
    if (args.devices != len(devices) or len(set(devices)) != len(devices)
            or torch.cuda.device_count() != args.devices or not args.smoke and args.devices != 16):
        raise ValueError('Grid requires the exact allocated device roster')
    logs = root/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    def lane(rank):
        for trial in cfg['trials'][rank::args.devices]:
            name = trial['name']
            opts = ['--smoke'] if args.smoke else []
            with (logs/(name+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-B',str(Path(__file__)), 'train', '--trial',name,*opts],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank]), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=min(len(cfg['trials']), args.devices)) as pool:
        list(pool.map(lane, range(min(len(cfg['trials']), args.devices))))
    verify(args.smoke)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest='command', required=True)
    cmd.add_parser('engineering-observations')
    for mode in ('prepare','train','grid','verify'):
        q = cmd.add_parser(mode)
        q.add_argument('--smoke', action='store_true')
        if mode == 'train':
            q.add_argument('--trial', required=True)
            q.add_argument('--device', default='cuda:0')
            q.add_argument('--stop-after', type=int)
            q.add_argument('--gate-rank', type=int)
        if mode == 'grid':
            q.add_argument('--devices', type=int, default=16)
    a = p.parse_args()
    accesses = training_access()
    if a.command == 'engineering-observations':
        engineering_observations()
    elif a.command == 'prepare':
        prepare(a.smoke)
    elif a.command == 'train':
        train(a)
    elif a.command == 'grid':
        grid(a)
    else:
        verify(a.smoke)
    if a.command == 'train' and a.smoke:
        _, _, root = paths(True)
        if a.gate_rank is not None:
            root = RUNTIME/'teacher_factorial_16gate'/f'lane-{a.gate_rank:02}'
        dest = root/a.trial/'input-access.json'
        if not dest.exists():
            store(dest, {'trial':a.trial,'n_recorded_paths':len(accesses),'files':sorted(accesses),
                         'heldout_state_arrays_opened':0})
