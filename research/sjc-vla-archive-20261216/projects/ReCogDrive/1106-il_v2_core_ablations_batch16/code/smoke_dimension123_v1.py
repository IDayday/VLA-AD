"""Serial locked DSW GPU0 smoke for user-requested D1/D2/D3."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import sys
import fcntl

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    lock_path=ROOT/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_path.open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
    base = read(ROOT / 'resources/NEW_BASELINE.json')
    paths = read(ROOT / 'resources/DIMENSION123_LIBRARY_V1.json')['libraries']
    results = []
    for path in paths:
        lib = read(path)
        assert lib['dimension'] in [1,2,3] and lib['K'] == 32
        assert lib['dose'] == base['dose'] == 1 and lib['D0'] == base['D0']
        artifact = Path(lib['artifact']['path'])
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == lib['artifact']['sha256']
        bank = np.load(artifact)
        assert bank['delta'].shape == (33, 384) and not bank['delta'][0].any()
        assert np.array_equal(bank['labels'], bank['original_labels'])
        assert np.array_equal(bank['teacher_permutation'], np.arange(base['pairs_count']))
        rms = np.sqrt(np.square(bank['delta'][1:].astype(float)).mean(1))
        assert np.all((rms < 1e-10) | (abs(rms - 2 * base['D0']) < 1e-7))
        folder = ROOT / 'feedback' / lib['branch'] / lib['variant']
        gate = folder / 'K32/DSW_GATE.json'
        if not gate.exists():
            logs = ROOT / 'logs/dimension123_dsw_v1'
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
                            actual_native_G_and_all_five_noises=True, finite_true_feedback=True,unique_float32_biases_including_Base=int(len(np.unique(bank['delta'],axis=0))),zero_biases_including_Base=int(np.sum(np.linalg.norm(bank['delta'],axis=1)<1e-10))))
        print('LOW_DIMENSION_DSW_PASS', lib['dimension'], flush=True)
    target = ROOT / 'resources/DIMENSION123_DSW_ACCEPTANCE_V1.json'
    with target.open('x') as handle:
        json.dump(dict(status='PASS_D123_ACTUAL_G_DSW_SMOKE',
                       time=datetime.datetime.now(datetime.timezone.utc).isoformat(), rows=results,
                       serial_single_card=True, not_a_formal_multicard_acceptance=True), handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
