"""Private outputs and existing frozen protocol; no global environment changes."""
from pathlib import Path
import os, sys, json, time, uuid, hashlib, datetime
ROOT = Path(__file__).resolve().parents[1]
W = ROOT.parents[1]
STAGE1 = ROOT.parent
VLM_SOURCE = W/'1106-il_v2_core_ablations_batch16/stage2_vlm_posttraining_distillation_v1'
B13 = W / '1102-repair_framework_consolidation_batch13'
B16 = W / '1106-il_v2_core_ablations_batch16'
NATIVE = B16 / 'stage2_native_posttraining_v1'
NV = W / '1102-navsim_v2_epdms_evaluation'
BRANCHES = ('R1_LORA_SFT','R2_LORA_GRPO','R3_JOINT_SFT','R4_JOINT_GRPO','R5_FULL_SFT','R6_LORA_DISTILL','R7_FULL_T')
sys.dont_write_bytecode = True

def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):
    for attempt in range(8):
        try: return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 7: raise
            time.sleep(min(3., .2 * 2 ** attempt))
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''): h.update(data)
    return h.hexdigest()
def ref(path): return dict(path=str(Path(path).resolve()), sha256=sha(path))
def save(path, value, replace=False):
    path = Path(path)
    assert path.resolve().is_relative_to(ROOT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    if replace: os.replace(temp, path)
    else: os.link(temp, path); temp.unlink()
def npz(path, **values):
    import numpy as np
    path = Path(path); assert path.resolve().is_relative_to(ROOT.resolve()) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('wb') as f: np.savez(f, **values)
    os.link(temp, path); temp.unlink(); return ref(path)
def branch_root(branch):
    assert branch in BRANCHES
    return ROOT / branch
def setup(label, kind='legacy'):
    sys.path.insert(0, str(B16 / 'frozen/train_v1'))
    import b13_common
    b13_common.TASKROOT = ROOT
    b13_common.environment('b19/' + label, kind)
    sys.path.insert(0, str(ROOT / 'code'))
def progress(done, total, phase):
    if os.environ.get('COMPUTE_POOL_RUN_DIR'):
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress as emit
        emit(done, total, phase)
