"""Serial DSW GPU0 smoke for the three requested additional dimensions."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    # The other DSW orchestrator cannot have a runnable GPU smoke yet.
    for slug in ['n13', 'n14', 'n15']:
        assert not (ROOT / f'accepted/B16_NEW_{slug}_S20261027.json').exists()
    base = read(ROOT / 'resources/NEW_BASELINE.json')
    paths = read(ROOT / 'resources/LOW_DIMENSION_LIBRARIES_V1.json')['libraries']
    results = []
    for path in paths:
        lib = read(path)
        assert lib['dimension'] in [8, 12, 16] and lib['K'] == 32
        assert lib['dose'] == base['dose'] == 1 and lib['D0'] == base['D0']
        artifact = Path(lib['artifact']['path'])
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == lib['artifact']['sha256']
        bank = np.load(artifact)
        assert bank['delta'].shape == (33, 384) and not bank['delta'][0].any()
        assert np.array_equal(bank['labels'], bank['original_labels'])
        assert np.array_equal(bank['teacher_permutation'], np.arange(base['pairs_count']))
        rms = np.sqrt(np.square(bank['delta'][1:].astype(float)).mean(1))
        assert np.max(abs(rms - 2 * base['D0'])) < 1e-7
        folder = ROOT / 'feedback' / lib['branch'] / lib['variant']
        gate = folder / 'K32/DSW_GATE.json'
        if not gate.exists():
            logs = ROOT / 'logs/low_dimensions_dsw_v1'
            logs.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, B16_LIBRARY_PATH=path, PYTHONDONTWRITEBYTECODE='1',
                       PYTHONPATH=os.pathsep.join([str(ROOT / 'frozen/feedback_v1'), str(ROOT / 'frozen/train_v1')]))
            with (logs / f"D{lib['dimension']}.log").open('x') as handle:
                subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'frozen/feedback_v1/b16_feedback_worker.py'),
                                '--scope', 'DSW', '--rank', '0', '--world', '1'], env=env,
                               stdout=handle, stderr=subprocess.STDOUT, check=True)
        proof = read(gate)
        assert proof['status'] == 'PASS_B13_IL_FULL_FEEDBACK_DSW'
        assert proof['five_noises'] and len(proof['exact_per_call_KV_parity']) == 2
        cases = list((folder / 'K32/DSW/cases').glob('*/COMPLETE.json'))
        assert len(cases) == 1
        data = np.load(read(cases[0])['arrays']['path'])
        assert data['trajectories'].shape == (1, 33, 5, 8, 3)
        assert np.isfinite(data['terms']).all() and np.isfinite(data['components']).all()
        assert np.array_equal(data['delta'][0], bank['delta'])
        results.append(dict(dimension=lib['dimension'], library=path, gate=str(gate),
                            actual_native_G_and_all_five_noises=True, finite_true_feedback=True))
        print('LOW_DIMENSION_DSW_PASS', lib['dimension'], flush=True)
    target = ROOT / 'resources/LOW_DIMENSION_DSW_ACCEPTANCE_V1.json'
    with target.open('x') as handle:
        json.dump(dict(status='PASS_THREE_LOW_DIMENSION_ACTUAL_G_DSW_SMOKES',
                       time=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows=results,
                       serial_single_card=True, not_a_formal_multicard_acceptance=True), handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
