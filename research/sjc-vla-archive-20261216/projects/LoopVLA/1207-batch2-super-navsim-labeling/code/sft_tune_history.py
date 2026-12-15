"""Recover short 1.5 s TUNE windows with an earlier measured ego pose."""
import numpy as np

from full_navtest import read, utc
from plan_probe import frames_in
from prepare import OFFSETS, local_trajectory, write_json
from sft_data import SFT, digest


def prepare_histories():
    manifest = SFT / 'tune.json'
    gaps = read(SFT / 'records/tune-history-gaps.json')
    examples = {row['token']: row for row in read(manifest)}
    recovered = {}
    for item in gaps:
        token = item['token']
        case = examples[token]
        index = case['frame_index']
        log = frames_in(case['raw_path'])
        window = log[index - 4:index + 1]
        if (len(window) != 5 or window[-1]['token'] != token or window[0]['sample_next'] != window[1]['token']
                or window[1]['sample_prev'] != window[0]['token']):
            raise ValueError(f'Cannot align the extra measured history frame for {token}')
        times = np.asarray([row['timestamp'] for row in window], dtype=np.int64)
        if not np.all((np.diff(times) > 400000) & (np.diff(times) < 600000)) or times[-1] - times[1] >= 1498000:
            raise ValueError(f'Invalid observed clock intervals for {token}')
        path = local_trajectory(times, np.array([row['ego2global_translation'] for row in window]),
                                np.array([row['ego2global_rotation'] for row in window]), times[-1], OFFSETS[:16])
        if path is None or path.shape != (16, 7) or not np.isfinite(path).all():
            raise ValueError(f'Missing recovered history for {token}')
        recovered[token] = {'token': token, 'source': 'previous_measured_navsim_pose',
                            'raw_tokens': [row['token'] for row in window], 'times_us': times.tolist(),
                            'trajectory': path.tolist()}
    if len(recovered) != len(gaps):
        raise ValueError('Recovered histories contain repeated tokens')
    write_json(SFT / 'tune-recovered-history.json', {'status': 'PASS', 'time': utc(), 'scene_count': len(examples),
               'recovered': len(recovered), 'manifest_sha256': digest(manifest), 'records': recovered})


if __name__ == '__main__':
    prepare_histories()
