"""Run the full one-seed NAVTEST evaluation with independent, resumable CPU scorers."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import socket
from statistics import mean
import subprocess
import sys
import time

from prepare import DATA, TASK, write_json

SEED = 20261121
TOTAL = 12146
RUN = TASK / f'work/navtest-s{SEED}'
MANIFEST = RUN / 'manifest.json'
PRED = RUN / 'predictions'
ERRORS = RUN / 'prediction-errors'
MODEL = 'Alpamayo2-Super'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    # CPFS can return ESTALE while an atomic replacement becomes visible.
    for attempt in range(4):
        try:
            return json.loads(path.read_bytes())
        except OSError as error:
            if error.errno not in (5, 11, 116) or attempt == 3:
                raise
            time.sleep(0.15 * (attempt + 1))


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(exist_ok=True)
    ERRORS.mkdir(exist_ok=True)
    contents = DATA.read_bytes()
    corpus = json.loads(contents)
    keys = ('token', 'raw_path', 'frame_index', 'sensor_root', 'log_name', 'session', 'metric_cache')
    scenes = [{key: corpus['rows'][i][key] for key in keys} for i in corpus['indices']['TEST']]
    index = TASK.parents[1] / 'Alpamayo/1127-batch4-edge-navsim-posttraining/selection/index/TEST.json'
    expected = {(token, log, frame) for token, log, frame in read(index)}
    actual = {(item['token'], item['log_name'], item['frame_index']) for item in scenes}
    if actual != expected or len(scenes) != len({row['token'] for row in scenes}) or len(scenes) != TOTAL:
        raise ValueError('NAVTEST differs from the accepted 12,146-scene split')
    probe = read(TASK / 'work/dsw-plan-score/cohort.json')[0]['token']
    scenes.sort(key=lambda item: (item['token'] != probe, item['log_name'], item['frame_index']))
    if MANIFEST.exists() and read(MANIFEST) != scenes:
        raise ValueError('Frozen NAVTEST manifest differs from disk')
    if not MANIFEST.exists():
        write_json(MANIFEST, scenes)
    identity = {'model': MODEL, 'seed': SEED, 'split': 'NAVTEST', 'scenes': TOTAL,
                'logs': len({case['log_name'] for case in scenes}),
                'sessions': len({case['session'] for case in scenes}),
                'probe_token': probe, 'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                'model_identity_sha256': hashlib.sha256((TASK / 'records/model-identity.json').read_bytes()).hexdigest(),
                'source_sha256': hashlib.sha256(contents).hexdigest(), 'device': 'DSW single PPU'}
    identity_path = RUN / 'identity.json'
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError('Existing run identity does not match inputs')
    if not identity_path.exists():
        write_json(identity_path, identity)
    print(identity, flush=True)


def check_prediction(prediction, token):
    import numpy as np
    identity = (prediction['token'], prediction['seeds'], prediction['model'], prediction['candidate_count'])
    if identity != (token, [SEED], MODEL, 1):
        raise ValueError(f'Prediction has the wrong identity for {token}')
    plan = np.asarray(prediction['plans'])
    if plan.shape != (1, 8, 3) or not np.isfinite(plan).all():
        raise ValueError(f'Trajectory has invalid coordinates for {token}')


def inference_mode(model, processor):
    request = RUN / 'concurrency-request.json'
    if not request.is_file():
        return 'serial'
    box = RUN / 'concurrency-check'
    chosen = box / 'accepted.json'
    if chosen.is_file():
        return read(chosen)['mode']
    from concurrency_probe import run

    gpu = run(model, processor, SEED, RUN)
    scorer = TASK / 'code/concurrency_score_check.py'
    children = []
    for version in (1, 2):
        with (box / f'inference-score-v{version}.log').open('w') as stream:
            children.append(subprocess.Popen([sys.executable, '-u', str(scorer), 'inference', str(version)],
                                            stdout=stream, stderr=subprocess.STDOUT))
    codes = [child.wait() for child in children]
    scores = [] if any(codes) else [read(box / f'inference-score-parity-v{v}.json') for v in (1, 2)]
    mode = 'serial'
    if (scores and all(version['prefetch']['exact'] for version in scores)
            and gpu['prefetch_parity']['max_abs_waypoint_error'] == 0
            and gpu['prefetch_parity']['coincident_cot'] == gpu['prefetch_parity']['scenes']
            and gpu['prefetch_gain'] > 1.02):
        mode = 'prefetch'
    batch = gpu.get('batch2_parity')
    batch_pass = bool(scores and batch and all(v['batch2']['exact'] for v in scores)
                      and batch['max_abs_waypoint_error'] == 0 and batch['coincident_cot'] == batch['scenes'])
    if batch_pass and gpu['batch2_gain'] > max(gpu['prefetch_gain'] if mode == 'prefetch' else 1.0, 1.02):
        mode = 'batch2'
    write_json(chosen, {'status': 'PASS', 'time': utc(), 'mode': mode, 'score_exit_codes': codes,
                       'batch2_parity': batch_pass, 'seed': SEED})
    print(f'NAVTEST steady inference mode: {mode}', flush=True)
    return mode


def inference_cases(mode, model, processor, cases):
    if mode == 'prefetch':
        from concurrency_probe import prefetch
        for case, future in prefetch(model, processor, cases):
            yield case, future, None
    elif mode == 'batch2':
        from concurrency_probe import batch_predict
        for start in range(0, len(cases), 2):
            group = cases[start:start + 2]
            predictions = batch_predict(model, processor, group, SEED) if len(group) == 2 else [None]
            for case, prediction in zip(group, predictions, strict=True):
                yield case, None, prediction
    else:
        for case in cases:
            yield case, None, None


def predict():
    import numpy as np
    import torch
    from alpamayo2_super import helper
    from annotate import load_model
    from plan_probe import OUTPUT, predict_case

    scenes = read(MANIFEST)
    probe = read(RUN / 'identity.json')['probe_token']
    pending = []
    completed = 0
    for case in scenes:
        token = case['token']
        destination = PRED / f'{token}.json'
        if destination.exists():
            check_prediction(read(destination), token)
            completed += 1
        else:
            pending.append(case)
    failed = 0
    new = 0
    timings = deque(maxlen=32)
    device = None
    mode = None
    pid = os.getpid()
    start = time.monotonic()
    def publish(status):
        elapsed = time.monotonic() - start
        data = {'status': status, 'utc': utc(), 'pid': pid, 'host': socket.gethostname(),
                'device': device, 'model': MODEL, 'seed': SEED, 'total': TOTAL,
                'predicted': completed, 'failed': failed, 'new': new, 'elapsed_seconds': elapsed,
                'inference_mode': mode, 'recent_mean_sec_per_scene': mean(timings) if timings else None}
        write_json(RUN / 'prediction-progress.json', data)
        return data

    publish('LOADING')
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('NAVTEST expects exactly one visible GPU')
    device = torch.cuda.get_device_name(0)
    model = load_model()
    processor = helper.get_processor(model.tokenizer, model.config)
    if (RUN / 'concurrency-request.json').is_file() and not (RUN / 'concurrency-check/accepted.json').is_file():
        publish('TUNING')
    mode = inference_mode(model, processor)
    publish('RUNNING')
    print(f'{MODEL} seed {SEED} on {device}; model ready in {time.monotonic() - start:.1f}s', flush=True)
    start_scene = time.monotonic()
    for case, future, prefabricated in inference_cases(mode, model, processor, pending):
        token = case['token']
        destination = PRED / f'{token}.json'
        failure = ERRORS / f'{token}.json'
        for attempt in range(1, 4):
            try:
                inputs = future.result() if attempt == 1 and future is not None else None
                prediction = prefabricated if prefabricated is not None else predict_case(model, processor, case, SEED, prepared=inputs)
                check_prediction(prediction, token)
                break
            except (OSError, ValueError) as error:
                if attempt == 3:
                    write_json(failure, {'token': token, 'utc': utc(), 'attempts': attempt,
                                         'error': f'{type(error).__name__}: {error}'})
                    print(f'PREDICTION ERROR {token} {error}', flush=True)
                    failed += 1
                else:
                    time.sleep(attempt * 0.2)
        else:
            publish('RUNNING')
            continue
        if token == probe:
            original = read(OUTPUT / 'predictions' / f'{token}.json')
            np.testing.assert_allclose(prediction['plans'], original['plans'], rtol=0, atol=1e-5)
            write_json(RUN / 'probe-parity.json', {'status': 'PASS', 'token': token, 'seed': SEED,
                       'max_abs_error': float(np.max(np.abs(np.asarray(prediction['plans']) - original['plans'])))})
        write_json(destination, prediction)
        failure.unlink(missing_ok=True)
        completed += 1
        new += 1
        now = time.monotonic()
        timings.append(now - start_scene)
        start_scene = now
        if new == 1 or new % 8 == 0 or completed == TOTAL:
            data = publish('RUNNING')
            print(f'{completed}/{TOTAL} predicted, {failed} failed, {data["recent_mean_sec_per_scene"]:.2f}s/scene', flush=True)
    result = publish('PASS' if completed == TOTAL else 'INCOMPLETE')
    result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    write_json(RUN / 'prediction-accepted.json', result)
    if completed != TOTAL:
        return 2
    return 0


def init_score_worker(version, function, settings):
    global SCORE_VERSION, SCORE_FUNCTION, SCORE_SETTINGS
    SCORE_VERSION, SCORE_FUNCTION, SCORE_SETTINGS = version, function, settings


def score_item(pair):
    case, prediction = pair
    return SCORE_FUNCTION(SCORE_VERSION, case, prediction, SCORE_SETTINGS)[0]


def wait_for_prediction(token):
    prediction_path = PRED / f'{token}.json'
    while not prediction_path.is_file():
        if (RUN / 'inference-exit.json').is_file() and not prediction_path.is_file():
            raise ValueError(f'Inference ended with missing prediction for {token}')
        if (ERRORS / f'{token}.json').is_file():
            raise ValueError(f'Prediction failed for {token}; see prediction-errors')
        time.sleep(2)
    prediction = read(prediction_path)
    check_prediction(prediction, token)
    return prediction


def score(version, workers=1, split='NAVTEST'):
    import pandas as pd
    from score_probe import SCORER

    sys.path.insert(0, str(SCORER))
    from score import runtime, scoring, score_case
    from aggregate import official_v2, V1_FIELDS, V2_FIELDS

    cache = RUN / f'cache-v{version}'
    cache.mkdir(exist_ok=True)
    for name in ('numba', 'mpl'):
        (cache / name).mkdir(exist_ok=True)
    os.environ.update(NUMBA_CACHE_DIR=str(cache / 'numba'), MPLCONFIGDIR=str(cache / 'mpl'))
    runtime(version)
    os.environ['NAVSIM_EXP_ROOT'] = str(cache)
    settings = scoring(version)
    scenes = read(MANIFEST)
    chunks = RUN / f'v{version}-chunks'
    chunks.mkdir(exist_ok=True)
    init_score_worker(version, score_case, settings)
    engine = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork'),
                                 initializer=init_score_worker, initargs=(version, score_case, settings)) if workers > 1 else nullcontext()
    all_scores = []
    with engine as pool:
        for begin in range(0, len(scenes), 32):
            batch = scenes[begin:begin + 32]
            path = chunks / f'{begin:05}.pkl'
            if path.exists():
                rows = pickle.loads(path.read_bytes())
                if [row['token'] for row in rows] != [case['token'] for case in batch] or any(row['seed'] != SEED for row in rows):
                    raise ValueError(f'Score block has the wrong scene list or seed: {path}')
            else:
                inputs = ((case, wait_for_prediction(case['token'])) for case in batch)
                if pool is None:
                    rows = list(map(score_item, inputs))
                else:
                    rows = list(pool.map(score_item, inputs, chunksize=4))
                temp = path.with_suffix('.tmp')
                temp.write_bytes(pickle.dumps(rows, protocol=5))
                temp.replace(path)
            all_scores.extend(rows)
            write_json(RUN / f'v{version}-progress.json', {'status': 'SCORING', 'utc': utc(), 'seed': SEED,
                       'version': version, 'workers': workers, 'scored': len(all_scores), 'total': TOTAL})
            print(f'v{version} {len(all_scores)}/{TOTAL} scored', flush=True)
    frame = pd.DataFrame(all_scores)
    if list(frame.token) != [row['token'] for row in scenes] or set(frame.seed) != {SEED}:
        raise ValueError('Full scored scene identities do not match the prediction manifest')
    if version == 2:
        frame, _ = official_v2(frame)
    if len(frame) != TOTAL or not frame.score.between(0, 1).all():
        raise ValueError('Final scores have incomplete coverage or invalid values')
    fields = V1_FIELDS if version == 1 else V2_FIELDS
    csv = RUN / f'v{version}-per-scene.csv'
    temp = csv.with_suffix('.tmp')
    frame[['token', 'seed', 'score', *fields]].to_csv(temp, index=False)
    temp.replace(csv)
    receipt = {'status': 'PASS', 'utc': utc(), 'split': split, 'seed': SEED, 'model': MODEL,
               'protocol': 'v1.1 PDMS' if version == 1 else 'v2.2 ePDMS', 'scored': len(frame),
               'value': float(frame.score.mean() * 100), 'csv': str(csv),
               'valid_by_field': {key: int(frame[key].notna().sum()) for key in fields}}
    write_json(RUN / f'v{version}-accepted.json', receipt)
    print(receipt, flush=True)


def finish():
    outputs = [read(RUN / name) for name in ('prediction-accepted.json', 'v1-accepted.json', 'v2-accepted.json')]
    identity = read(RUN / 'identity.json')
    if any(row['status'] != 'PASS' or row['seed'] != SEED or row['model'] != MODEL for row in outputs):
        raise ValueError('NAVTEST inference and both scorer receipts must pass')
    result = identity | {'status': 'PASS', 'utc': utc(), 'predicted': outputs[0]['predicted'],
                         'PDMS': outputs[1]['value'], 'ePDMS': outputs[2]['value'],
                         'extended_comfort_count': outputs[2]['valid_by_field']['two_frame_extended_comfort']}
    if 'dlc_scenes' in outputs[0]:
        result.update(device='DSW + DLC PPU-ZW810E', dsw_scenes=outputs[0]['dsw_scenes'], dlc_scenes=outputs[0]['dlc_scenes'])
    write_json(RUN / 'ACCEPTED.json', result)
    print(result, flush=True)
    from report import main as publish_report
    publish_report()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'predict', 'score', 'finish'))
    parser.add_argument('--version', type=int, choices=(1, 2))
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2, 4))
    args = parser.parse_args()
    if args.action == 'score':
        if args.version is None:
            parser.error('score requires --version')
        return score(args.version, args.workers)
    return {'prepare': prepare, 'predict': predict, 'finish': finish}[args.action]()


if __name__ == '__main__':
    sys.exit(main())
