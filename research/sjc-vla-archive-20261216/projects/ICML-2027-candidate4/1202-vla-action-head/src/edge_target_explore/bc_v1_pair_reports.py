"""Attach certified recording IDs to existing native v1 metric rows."""

import argparse
from unittest.mock import patch

from anchor_explore import ROOT as ORIGINAL, read
from recording_selection import per_scene


def v1_report(study):
    if study == 'permutation':
        import bc_permutation as experiment
    else:
        import bc_offset_score as experiment
    existing = ORIGINAL / 'NAVTEST/v2'
    recordings = per_scene(existing, read(existing / 'complete.json'), 'bc-mean-joint-a33')['log_name']
    if len(recordings) != 12146 or recordings.str.rsplit('_', n=2).str[0].nunique() != 44:
        raise ValueError('Unexpected independent NAVTEST native token-to-recording roster')

    def add_recording(directory, manifest, arm):
        frame = per_scene(directory, manifest, arm)
        if not frame.index.equals(recordings.index):
            raise ValueError('The exact v1 tokens do not match certified recording groups')
        if 'log_name' in frame and not frame['log_name'].equals(recordings):
            raise ValueError('Native v1 output supplied different recording identity')
        return frame.assign(log_name=recordings)

    with patch.object(experiment, 'per_scene', add_recording):
        experiment.native('v1')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', choices=('permutation', 'paired-offset'))
    v1_report(p.parse_args().study)
