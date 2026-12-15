"""Isolated K32 visual-scene ablation files and frozen-source identities."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
W = B16.parent
NV = W / '1102-navsim_v2_epdms_evaluation'
B8 = W / '1028-drivor_trajectory_selection_batch8/stage2'
RAW = B8 / 'cache/visual_raw_v1/full'
GROUP = 'b16_k32_visual_ablation_v1'
sys.dont_write_bytecode = True


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def save(path, value, replace=False):
    path = Path(path).resolve()
    assert path.is_relative_to(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    if replace:
        os.replace(tmp, path)
    else:
        os.link(tmp, path); tmp.unlink()


def setup(label):
    sys.path.insert(0, str(B16 / 'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT = ROOT
    b13_common.environment('visual/' + str(os.getpid()) + '/' + label, 'drivor')
    import navsim.agents
    native_agents = '/mnt/yehr_workspace/DrivoR/navsim/agents'
    if native_agents not in navsim.agents.__path__:
        navsim.agents.__path__.append(native_agents)
    sys.path.insert(0, str(ROOT / 'code'))


def progress(done, total, phase):
    if os.environ.get('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done, total, phase)
