"""Summarize official NAVTRAIN development results for spatial controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from pack_labels import atomic_json
from paired_results import contrast
from vlm_adapt_data import Panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    source = Panel('TUNE-dev')
    sessions = {row['token']:row['session'] for row in source.rows}
    fit = json.loads((a.fit/'PASS.json').read_text())
    scoring = json.loads((a.native/'PASS.json').read_text())
    if fit['status'] != 'PASS' or scoring['status'] != 'PASS':
        raise ValueError('Fit and scorer need accepted receipts')
    modes = fit['modes']
    if 'projected' not in modes or len(modes) < 2:
        raise ValueError('Missing the projected arm or its matched controls')
    seeds = fit['seeds']
    result = {}
    for version in ('v1.1','v2.2'):
        path = a.native/version
        receipt = json.loads((path/'summary.json').read_text())
        labels = {mode:[f'spatial_vlm-{mode}-s{seed}' for seed in seeds] for mode in modes}
        swaps = {mode:[entry['name'] for entry in fit.get('geometry_swaps', [])
                        if entry['original'] == mode] for mode in ('projected','command')}
        expected = {name for names in labels.values() for name in names}
        expected.update(name for names in swaps.values() for name in names)
        if receipt['tokens'] != len(sessions) or receipt['split'] != 'TUNE' or set(receipt['policies']) != expected:
            raise ValueError(f'Unexpected scoring population or unmatched arms at {path}')
        values = {mode:[receipt['policies'][name]['metrics']['score'] for name in labels[mode]] for mode in modes}
        result[version] = {'score_by_seed':values,'mean_score':{m:float(np.mean(vals)) for m,vals in values.items()},
                           'comparisons':{other:contrast(path,labels['projected'],labels[other],sessions,
                                                       np.random.default_rng(12022026),4000)
                                          for other in modes if other != 'projected'}}
        if swaps['projected'] and swaps['command']:
            direct = (('projected_fit',labels['projected'],swaps['projected']),
                      ('command_fit',swaps['command'],labels['command']))
            result[version]['same_checkpoint_geometry'] = {
                name:contrast(path,exe,cmd,sessions,np.random.default_rng(12022026),4000)
                for name,exe,cmd in direct
            }
    atomic_json(a.out,{'status':'PASS','train_rows':fit['train_count'],'dev_rows':len(sessions),
                       'source_recordings':len(set(sessions.values())),'epochs':fit['epochs'],'seeds':seeds,
                       'units':'fraction','versions':result})


if __name__ == '__main__':
    main()
