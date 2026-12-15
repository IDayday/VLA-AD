"""Serial DSW smokes, then immediate lower-priority full-workflow promotion."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time
import numpy as np
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent


def main():
    assert socket.gethostname().startswith('dsw-')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    manifest = ROOT / 'resources/STATIC_LIBRARIES_V1.json'
    while not manifest.exists(): time.sleep(15)
    libraries = read(manifest)['libraries']
    assert len(libraries) == 12
    # Verify that the independently computed bases are identical at each data fraction.
    for percent in [25, 50, 75]:
        arrays = [np.load(read(row['path'])['artifact']['path'])
                  for row in libraries if read(row['path'])['variant'].startswith(f'S207_P{percent}_')]
        assert len(arrays) == 3
        assert all(np.array_equal(x['basis'], arrays[0]['basis']) for x in arrays)
        assert all(np.array_equal(x['pair_indices'], arrays[0]['pair_indices']) for x in arrays)
    completed = []
    for index, entry in enumerate(libraries):
        path = entry['path']; lib = read(path); K = lib['K']; slug = f'static{index:02d}'
        assert ref(path) == entry
        target = B16 / 'feedback/S2' / lib['variant'] / f'K{K}'
        gate = target / 'DSW_GATE.json'
        if not gate.exists():
            log = ROOT / 'logs' / f'{slug}_DSW.log'
            environment = dict(os.environ, B16_LIBRARY_PATH=path,
                               PYTHONDONTWRITEBYTECODE='1',
                               PYTHONPATH=os.pathsep.join([str(B16 / 'frozen/feedback_v1'),
                                                        str(B16 / 'frozen/train_v1')]))
            with log.open('x') as handle:
                subprocess.run([sys.executable, '-u', '-B', B16 / 'frozen/feedback_v1/b16_feedback_worker.py',
                                '--scope', 'DSW', '--rank', '0', '--world', '1'],
                               env=environment, stdout=handle, stderr=subprocess.STDOUT, check=True)
        d = read(gate)
        assert d['status'] == 'PASS_B13_IL_FULL_FEEDBACK_DSW' and d['five_noises']
        assert len(d['exact_per_call_KV_parity']) == 2
        subprocess.run([sys.executable, '-u', '-B', ROOT / 'code/static_workflow_dispatch_v1.py',
                        'dispatch', '--library', path, '--slug', slug], check=True)
        completed.append(dict(slug=slug, library=entry, DSW_gate=ref(gate),
                              task_graph=ref(ROOT / 'resources' / (slug + '_TASK_GRAPH_V1.json'))))
        print('S2_DSW_ACCEPTED_AND_PROMOTED', index + 1, len(libraries), lib['variant'], flush=True)
    save(ROOT / 'resources/STATIC_DSW_PROMOTION_COMPLETE_V1.json', dict(
        status='COMPLETE_B16_S2_STATIC_DSW_AND_DISPATCH', models=completed,
        serial_DSW_single_card=True, public_dynamic_queue=True,
        no_DLC_single_card_smokes=True, first_stage_priority_retained=True))


if __name__ == '__main__':
    main()
