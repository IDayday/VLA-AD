"""Single-card DSW check, then own higher-priority complete GT-only workflow."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import static_workflow_dispatch_v1 as driver
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent


def main():
    assert socket.gethostname().startswith('dsw-')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    path = ROOT / 'libraries/S204_GT_QUALITY_K32/COMPLETE.json'
    lib = read(path)
    assert lib['kind'] == 'S204_GT_QUALITY' and lib['K'] == 32
    target = B16 / 'feedback/S2' / lib['variant'] / 'K32'
    gate = target / 'DSW_GATE.json'
    if not gate.exists():
        environment = dict(os.environ, B16_LIBRARY_PATH=str(path),
                           PYTHONDONTWRITEBYTECODE='1',
                           PYTHONPATH=os.pathsep.join([str(B16 / 'frozen/feedback_v1'),
                                                      str(B16 / 'frozen/train_v1')]))
        with (ROOT / 'logs/GT_quality_DSW_v1.log').open('x') as handle:
            subprocess.run([sys.executable, '-u', '-B', B16 / 'frozen/feedback_v1/b16_feedback_worker.py',
                            '--scope', 'DSW', '--rank', '0', '--world', '1'], env=environment,
                           stdout=handle, stderr=subprocess.STDOUT, check=True)
    assert read(gate)['status'] == 'PASS_B13_IL_FULL_FEEDBACK_DSW'
    assert len(read(gate)['exact_per_call_KV_parity']) == 2
    driver.GROUP = 'b16_s2_GT_quality_v1'
    original = driver.submit
    def submit(ident, gpus, cpus, memory, priority, parents, argv, codes=(), required=()):
        # Preserve first-stage priorities and the remaining S2 relative order;
        # do not inherit S2-07's lower priority from the generic dispatcher.
        if ident.endswith('_real16_v1'): priority = 142
        elif '_feedback_p' in ident: priority = 147
        return original(ident, gpus, cpus, memory, priority, parents, argv, codes, required)
    driver.submit = submit
    driver.dispatch(str(path), 'GT_quality')
    save(ROOT / 'resources/S204_GT_DSW_AND_PROMOTION_V1.json', dict(
        status='PASS_S204_GT_ONLY_NATIVE_DSW_AND_PUBLIC_PROMOTION',
        library=ref(path), DSW_gate=ref(gate),
        task_graph=ref(ROOT / 'resources/GT_quality_TASK_GRAPH_V1.json'),
        dispatcher=ref(Path(__file__)), no_new_quality_filter=True))


if __name__ == '__main__':
    main()
