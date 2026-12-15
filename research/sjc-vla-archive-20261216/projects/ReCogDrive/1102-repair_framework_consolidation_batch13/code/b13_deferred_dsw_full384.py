"""One deferred DSW-only engineering action; quiet, durable, never consumes DLC."""
from b13_common import *
from b13_il_fullspace_control import BASE
import socket


def main():
    assert socket.gethostname().startswith('dsw-')
    folder = BASE / 'deferred_DSW_A'; folder.mkdir(parents=True, exist_ok=True)
    marker = BASE / 'A_DSW_GATE.json'; ready = BASE / 'CONFIGS.json'
    script = Path(__file__).parent / 'b13_il_full384_workflow.py'; expected = sha(script)
    printed = False
    while not ready.exists():
        atomic(folder / 'LIVE.json', dict(status='WAITING_OWN_FULL_FEEDBACK_CONFIGS', time=stamp(),
            pid=os.getpid(), hostname=socket.gethostname(), required=str(ready)))
        if not printed:
            print('DEFERRED_DSW_FULL384_A_WAITING', flush=True); printed = True
        time.sleep(60)
    assert read(ready)['status'] == 'READY_SUPPLEMENT_IL_FULL384_NATIVE_WORKFLOWS'
    assert sha(script) == expected
    if marker.exists():
        assert read(marker)['status'] == 'PASS_SUPPLEMENT_IL_FULL384_NATIVE_A_DSW'
    else:
        # Check availability without sharing a card with another training job.
        import torch
        while torch.cuda.mem_get_info()[0] <= 80 * (1 << 30):
            atomic(folder / 'LIVE.json', dict(status='WAITING_DSW_SINGLE_GPU_FREE_MEMORY',
                time=stamp(), pid=os.getpid()))
            time.sleep(60)
        with (folder / 'A_smoke.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(script), 'A_smoke'],
                cwd=W, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1'),
                stdout=log, stderr=subprocess.STDOUT)
            print('DEFERRED_DSW_FULL384_A_STARTED', child.pid, flush=True)
            child.wait()
        assert child.returncode == 0, child.returncode
        assert read(marker)['status'] == 'PASS_SUPPLEMENT_IL_FULL384_NATIVE_A_DSW'
    atomic(folder / 'COMPLETE.json', dict(status='PASS_DEFERRED_DSW_ONLY_FULL384_A', time=stamp(),
        hostname=socket.gethostname(), source=ref(script), gate=ref(marker), no_DLC_single_card_claim=True), True)
    print('DEFERRED_DSW_FULL384_A_COMPLETE', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        atomic(BASE / 'deferred_DSW_A/EVENT.json', dict(status='DEFERRED_DSW_FULL384_NEEDS_REVIEW',
            time=stamp(), error_type=type(error).__name__, detail=str(error)))
        raise
