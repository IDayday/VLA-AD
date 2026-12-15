"""CPU-only first-five-minute content acceptance of each required K feedback."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import numpy as np

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'
POOL = Path('/mnt/workspace/compute-pool/pools/main')


def read(p):
    return json.loads(Path(p).read_text())


def ref(p):
    p = Path(p).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main(K):
    ident = f'b16_a5_k{K}_feedback_s00_v2'
    started = read(POOL / 'claims' / ident / 'STARTED.json')
    seconds = (datetime.datetime.now(datetime.timezone.utc) -
               datetime.datetime.fromisoformat(started['time'])).total_seconds()
    assert seconds >= 300, ('Wait until five minutes after start', seconds)
    assert len(started['allocation']['devices']) == 16
    library_path = R / f'libraries/NEW/A5_K_D48_K{K}_C0/COMPLETE.json'
    library = read(library_path)
    fixed = np.load(library['artifact']['path'])['delta']
    assert fixed.shape == (K + 1, 384) and not fixed[0].any()
    folder = R / 'feedback' / library['branch'] / library['variant'] / f'K{K}/formal/cases'
    rows = []
    for case in folder.iterdir():
        proof = case / 'COMPLETE.json'
        if not proof.exists():
            continue
        value = read(proof)
        arrays = np.load(value['arrays']['path'])
        assert value['K'] == K and value['doses'] == [1.]
        assert value['library'] == ref(library_path)
        assert value['population'] in ['TRAIN', 'TUNE', 'TEST']
        assert arrays['trajectories'].shape == (1, K + 1, 5, 8, 3)
        assert arrays['terms'].shape == (1, K + 1, 5, 3)
        assert arrays['states'].dtype == np.float64
        assert np.array_equal(arrays['delta'][0], fixed)
        for key in ['trajectories', 'terms', 'states', 'components', 'conditional_own', 'conditional_marginal']:
            assert np.isfinite(arrays[key]).all(), (value['index'], key)
        if value['teacher32']:
            assert value['population'] == 'TRAIN'
            assert arrays['teacher_final'].shape == (1, K + 1, 8, 3)
            assert np.isfinite(arrays['teacher_final']).all()
        rows.append(dict(index=value['index'], population=value['population'], teacher32=value['teacher32'], source=ref(proof)))
        if len(rows) == 4:
            break
    assert len(rows) == 4
    output = OUT / 'acceptance' / f'K{K}_FIRST_FORMAL_FEEDBACK_CONTENT_V1.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump(dict(status='PASS_K23_FIRST_FORMAL_FEEDBACK_CONTENT',
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(), K=K,
            task=ident, node=started['owner']['node'], seconds_after_start=seconds,
            library=ref(library_path), rows=rows, CPU_only=True,
            full_ordinary_Oracle_and_training_acceptance_still_required=True), handle, indent=2)
        handle.write('\n')
    print('K23_FIRST_FORMAL_FEEDBACK_CONTENT_PASS', K, seconds, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--K', type=int, choices=[2, 3], required=True)
    main(parser.parse_args().K)
