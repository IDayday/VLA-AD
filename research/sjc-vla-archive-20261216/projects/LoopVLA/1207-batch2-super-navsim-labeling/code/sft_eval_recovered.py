"""Apply the audited TUNE-only history supplement to the released evaluator."""
from pathlib import Path

import numpy as np

from full_navtest import read
import plan_probe
from sft_data import SFT, digest
import sft_eval


def main():
    data = read(SFT / 'tune-recovered-history.json')
    if data['status'] != 'PASS' or data['manifest_sha256'] != digest(SFT / 'tune.json'):
        raise ValueError('The recovered histories do not match frozen TUNE')
    baseline = plan_probe.history_input

    def history_input(case):
        record = data['records'].get(case['token'])
        if record is None:
            return baseline(case)
        index = case['frame_index']
        log = plan_probe.frames_in(case['raw_path'])
        frames = dict(enumerate(log[index - 3:index + 1], start=index - 3))
        if [r['token'] for r in frames.values()] != record['raw_tokens'][1:]:
            raise ValueError(f"Recovered history camera alignment changed for {case['token']}")
        command = int(np.argmax(frames[index]['driving_command']))
        return frames, np.asarray(record['trajectory'], dtype=np.float32), command

    plan_probe.history_input = history_input
    # The existing evaluation driver spawns its own program for device and scoring ranks.
    sft_eval.__file__ = str(Path(__file__).resolve())
    return sft_eval.main()


if __name__ == '__main__':
    main()
