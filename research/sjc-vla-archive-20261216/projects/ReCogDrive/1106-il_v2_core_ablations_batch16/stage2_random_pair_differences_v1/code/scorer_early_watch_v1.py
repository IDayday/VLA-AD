"""Read-only 5-minute scientific checks for the six new formal scorers."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import os
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
POOL = Path('/mnt/workspace/compute-pool/pools/main')
FOLDER = ROOT / 'resources/scorer_early_watch_v1'


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def reference(path):
    path = Path(path)
    return {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def save(path, value, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if replace:
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        temporary.write_text(text)
        os.replace(temporary, path)
    else:
        with path.open('x') as stream:
            stream.write(text)


def one(scope, model):
    proof = scope / 'acceptance' / model['slug'] / 'EARLY_F_V1.json'
    if proof.exists():
        assert read(proof)['status'] == 'PASS_FORMAL_SCORER_EARLY_CONTENT'
        return True
    start = POOL / 'claims' / model['F_formal_task'] / 'STARTED.json'
    if not start.exists():
        return False
    result = POOL / 'results' / (model['F_formal_task'] + '.json')
    if result.exists():
        assert read(result)['status'] == 'COMPLETE', ('noncomplete_formal_scorer', str(result))
    elapsed = time.time() - datetime.datetime.fromisoformat(read(start)['time']).timestamp()
    if elapsed < 300 and not result.exists():
        return False
    config = read(model['config'])
    run = Path(config['workflow_root']) / 'scorers' / config['name'] / 'formal'
    progress_path = run / 'LIVE.json'
    if not progress_path.exists() and elapsed < 600:
        return False
    progress = read(progress_path)
    assert progress['epoch'] in range(1, 5)
    assert all(math.isfinite(progress[k]) for k in ('loss', 'component', 'ranking', 'gradient', 'seconds'))
    assert progress['gradient'] > 0
    initialization_path = run / 'INITIALIZATION.json'
    initialization = read(initialization_path)
    assert initialization['IL_feedback'] == reference(config['feedback'])
    prediction = Path(config['workflow_root']) / 'predictions' / config['name'] / 'formal/COMPLETE.json'
    assert initialization['behavior_prediction'] == reference(prediction)
    assert initialization['views'] == 'current front only'
    assert initialization['score_weights'] == dict(NC=10, DAC=13, DDC=6, TTC=14, EP=15, comfort=2)
    assert initialization['no_historical_learned_init'] and initialization['no_new_component_heads']
    assert initialization['updated'] == ['attention', 'heads']
    assert len(read(POOL / 'claims' / model['F_formal_task'] / 'STARTED.json')['allocation']['devices']) == 16
    save(proof, dict(status='PASS_FORMAL_SCORER_EARLY_CONTENT', time=stamp(),
        task=model['F_formal_task'], elapsed_seconds=elapsed, progress_snapshot=progress,
        initialization=reference(initialization_path), own_feedback=reference(config['feedback']),
        own_full_prediction=reference(prediction), actual_allocated_cards=16,
        finite_nonzero_gradient=True, not_a_complete_course_or_final_policy_acceptance=True))
    print('B16_RANDOM_FRONTEND_SCORER_EARLY_PASS ' + json.dumps(dict(
        scope=scope.name, model=model['slug'], epoch=progress['epoch'], step=progress['step'],
        elapsed_seconds=elapsed, proof=str(proof))), flush=True)
    return True


def main():
    folders = [ROOT, B16 / 'stage2_random_group_free_v1']
    models = [(folder, model) for folder in folders for model in read(folder / 'resources/TASK_GRAPH_V1.json')['models']]
    while True:
        try:
            completed = sum(one(scope, model) for scope, model in models)
        except Exception as error:
            save(FOLDER / 'ATTENTION.json', dict(status='SCIENTIFIC_REVIEW_NEEDED', time=stamp(),
                error=type(error).__name__, message=str(error)), replace=True)
            print('B16_RANDOM_FRONTEND_SCORER_EARLY_ATTENTION ' + repr(error), flush=True)
            raise
        save(FOLDER / 'LIVE.json', dict(status='ACTIVE_FORMAL_SCORER_CONTENT_CHECKS',
            pid=os.getpid(), time=stamp(), checked=completed, models=len(models)), replace=True)
        if completed == len(models):
            save(FOLDER / 'COMPLETE.json', dict(status='PASS_SIX_FORMAL_SCORER_CONTENT_EARLY_CHECKS',
                time=stamp(), checks=completed))
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
