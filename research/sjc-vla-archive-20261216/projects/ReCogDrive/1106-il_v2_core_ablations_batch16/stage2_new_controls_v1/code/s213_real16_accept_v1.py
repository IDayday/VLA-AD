"""Check real sixteen-card feedback against the exact DSW sample, without writes to the policy gate."""
from pathlib import Path
import argparse
import datetime
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def main(path):
    library = read(path)
    folder = ROOT / 'feedback' / library['branch'] / library['variant'] / 'K32'
    ranks = [read(folder / f'real16/workers/rank{i:03d}/COMPLETE.json') for i in range(64)]
    assert all(x['scenes'] == 2 and x['K'] == 32 for x in ranks)
    assert len({x['physical_device'] for x in ranks}) == 16
    actual = list((folder / 'real16/cases').glob('*/COMPLETE.json'))
    assert len(actual) == 128 and len({read(x)['index'] for x in actual}) == 128
    dsw = list((folder / 'DSW/cases').glob('*/COMPLETE.json'))
    assert len(dsw) == 1
    first = read(dsw[0])
    left = np.load(first['arrays']['path'])
    right = np.load(read(folder / 'real16/cases' / first['token'] / 'COMPLETE.json')['arrays']['path'])
    trajectory_error = float(abs(left['trajectories'] - right['trajectories']).max())
    assert trajectory_error < 2e-4
    assert np.array_equal(left['delta'], right['delta'])
    assert np.array_equal(left['components'][..., :2], right['components'][..., :2])
    terms_error = float(abs(left['terms'] - right['terms']).max())
    assert terms_error < 1e-8
    with (folder / 'REAL16_ACCEPTANCE_V1.json').open('x') as handle:
        json.dump(dict(status='PASS_S213_RANDOM_LIBRARY_ACTUAL_G_REAL16',
                       time=datetime.datetime.now(datetime.timezone.utc).isoformat(), library=path,
                       scenes=128, devices=16, workers=64, five_noises=True,
                       DSW_matched_trajectory_error=trajectory_error,
                       DSW_true_terms_error=terms_error, DSW_NC_DAC_exact=True,
                       full_population_ordinary_and_Oracle_still_required=True), handle, indent=2)
        handle.write('\n')
    print('S213_RANDOM_LIBRARY_REAL16_ACCEPTED', library['dimension'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', required=True)
    main(parser.parse_args().library)
