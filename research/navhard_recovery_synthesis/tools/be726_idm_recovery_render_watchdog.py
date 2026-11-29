"""Run the fixed single-scene probe under conservative shared-device monitoring.

Free-memory change is only a coarse aggregate proxy: other users can allocate or
free concurrently and native allocations can occur between polls. This is not a
hard per-process memory cap. Only this watchdog's child process group is stopped.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'operations/be726_idm_recovery_render_20261126'
UUID = 'GPU-9fc2fbfb-ed41-91f6-5c97-e4547e2a2b94'
MIN_START_MIB = 24576
MIN_FREE_MIB = 16384
MAX_AGGREGATE_DROP_MIB = 10240
TIMEOUT_S = 600


def read_gpu():
    row = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,memory.free',
        '--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(',')
    uuid, free = row[0].strip(), int(row[1].strip())
    if uuid != UUID:
        raise RuntimeError('GPU identity changed')
    return free


def stop_child(child):
    if child is None or child.poll() is not None: return
    os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=8)


def on_signal(signum, _frame):
    raise InterruptedError(f'watchdog received signal {signum}')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'WATCHDOG.json'
    if path.exists(): raise RuntimeError('refusing to overwrite watchdog record')
    start=time.monotonic(); baseline=read_gpu()
    if baseline < MIN_START_MIB: raise RuntimeError(f'insufficient GPU free: {baseline}')
    child=None; lowest=baseline; reason='unknown'; code=1
    try:
        child=subprocess.Popen(['timeout','--signal=TERM','--kill-after=15s','600s',
            sys.executable,str(ROOT/'tools/render_be726_idm_recovery_pair.py'),'--output',str(OUT/'renders')],start_new_session=True)
        while child.poll() is None:
            current=read_gpu();lowest=min(lowest,current)
            if current < MIN_FREE_MIB:
                reason='aggregate_free_below_floor';break
            if baseline-current > MAX_AGGREGATE_DROP_MIB:
                reason='aggregate_free_drop_above_limit';break
            if time.monotonic()-start > TIMEOUT_S:
                reason='wall_timeout';break
            time.sleep(.5)
        if reason != 'unknown':
            stop_child(child)  # Preserve a previously observed limit even if the child just exited.
        elif child.poll() is None:
            reason='unexpected_live_child';stop_child(child)
        else:
            code=child.returncode;reason='child_exit'
    except Exception as exc:
        reason=f'watchdog_exception: {exc!r}'
        raise
    finally:
        stop_child(child)
        record={'status':'finished' if reason=='child_exit' else 'stopped', 'reason':reason,
            'child_returncode':code,'gpu_uuid':UUID,'initial_free_mib':baseline,'lowest_sampled_free_mib':lowest,
            'min_free_mib':MIN_FREE_MIB,'max_aggregate_free_drop_mib':MAX_AGGREGATE_DROP_MIB,
            'poll_interval_seconds':.5,'wall_seconds':time.monotonic()-start,
            'limitation':'aggregate and sampled; not a hard graphics/native per-process memory cap'}
        path.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    if code != 0 or reason != 'child_exit': raise SystemExit(code if code else 1)


if __name__ == '__main__': main()
