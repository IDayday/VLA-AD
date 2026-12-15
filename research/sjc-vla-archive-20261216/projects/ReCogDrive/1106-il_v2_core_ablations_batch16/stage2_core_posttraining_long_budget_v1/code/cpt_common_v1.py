"""Isolated long-budget posttraining assets; no writes to historical experiments."""
from pathlib import Path
import datetime, hashlib, json, os, sys, time, uuid

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
W = B16.parent
B13 = W / '1102-repair_framework_consolidation_batch13'
NV = W / '1102-navsim_v2_epdms_evaluation'
IL = NV / 'il_baseline'
NATIVE = B16 / 'stage2_native_posttraining_v1'
VP = B16 / 'stage2_vlm_posttraining_distillation_v1'
GROUP = 'b16_core_posttraining_long_budget_v1'
SEED = 20261027


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    for attempt in range(8):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 7:
                raise
            time.sleep(min(3, .2 * 2 ** attempt))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def save(path, value, replace=False):
    path = Path(path)
    assert path.resolve().is_relative_to(ROOT.resolve()), str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    if replace:
        os.replace(temporary, path)
    else:
        os.link(temporary, path)
        temporary.unlink()


def setup(label, kind='legacy'):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(B16 / 'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT = ROOT
    b13_common.environment('cpt/' + str(os.getpid()) + '/' + label, kind)
    sys.path.insert(0, str(ROOT / 'code'))


def progress(done, total, phase):
    if os.environ.get('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done, total, phase)


def evaluation_seed(token, noise=0):
    return int(hashlib.sha256(f'{token}|20261008|{noise}'.encode()).hexdigest()[:8], 16)
