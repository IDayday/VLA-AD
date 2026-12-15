"""Summarize the authorized TUNE confirmation without opening target score files."""

import argparse
import json
from pathlib import Path

import numpy as np

from pack_labels import atomic_json
from paired_results import contrast
from spatial_vlm_formal import CONFIRM, read_freeze
from spatial_vlm_geometry import READ_MODES
from vlm_prefix import TASK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--specs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    spec, sha = read_freeze(a.specs)
    # This command intentionally has no option to open either formal target arm.
    directory = TASK/'evidence/native/spatial_vlm-confirmation-v1'
    coverage = json.loads((directory/'COVERAGE.json').read_text())
    panels = json.loads(CONFIRM.read_text())
    tokens = set(panels['tokens'])
    raw = json.loads((TASK/'cache/vlm-manifests/TUNE.json').read_text())['rows']
    sessions = {row['token']:row['session'] for row in raw if row['token'] in tokens}
    if (coverage['status']!='PASS' or coverage['split']!='TUNE' or coverage['spec_sha256']!=sha
            or coverage['rows']!=15859 or len(sessions)!=15859 or len(set(sessions.values()))!=26):
        raise ValueError('TUNE confirmation receipt or coverage does not match the freeze')
    values = {}
    for version in ('v1.1','v2.2'):
        path = directory/version
        raw_scores = json.loads((path/'summary.json').read_text())
        modes = {}
        for mode in READ_MODES:
            base = f'spatial_vlm-{mode}'
            by_seed = [raw_scores['policies'][f'{base}-s{seed}']['metrics']['score'] for seed in spec['seeds']]
            modes[mode] = {'single_seed_scores':by_seed,'single_seed_mean':float(np.mean(by_seed)),
                           'shared_k64_ensemble':raw_scores['policies'][base+'-ensemble']['metrics']['score']}
        pairs = {}
        for control in READ_MODES:
            if control == 'projected':
                continue
            names = [f'spatial_vlm-projected-s{seed}' for seed in spec['seeds']]
            reference = [f'spatial_vlm-{control}-s{seed}' for seed in spec['seeds']]
            pairs[control] = {
                'single':contrast(path,names,reference,sessions,np.random.default_rng(12022026),4000),
                'ensemble':contrast(path,['spatial_vlm-projected-ensemble'],[f'spatial_vlm-{control}-ensemble'],
                                    sessions,np.random.default_rng(12022026),4000),
            }
        values[version] = {'modes':modes,'projected_minus_control':pairs}
    atomic_json(a.out,{'status':'PASS','split':'TUNE','panel':'confirmation','coverage':15859,
                       'sessions':26,'past_regular_controls_seen':True,'units':'fraction',
                       'epoch':spec['selected_epoch'],'spec_sha256':sha,'seeds':spec['seeds'],'versions':values})


if __name__ == '__main__':
    main()
