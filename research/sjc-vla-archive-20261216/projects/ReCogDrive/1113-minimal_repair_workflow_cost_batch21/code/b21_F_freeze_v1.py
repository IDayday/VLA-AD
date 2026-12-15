"""Freeze the highest complete official TUNE result; ties choose the earlier epoch."""
from b21_common_v1 import *
import argparse


def main(a):
    import numpy as np
    cfg=read(a.config);workflow=Path(cfg['workflow_root']);root=workflow/'evaluation/formal'
    summary=read(root/'TUNE/COMPLETE.json');assert not summary['engineering_only']
    curves=[read(row['path']) for row in summary['rows']]
    assert sorted(row['epoch'] for row in curves)==list(range(5))
    assert all(row['scenes']==17475 and row['population']=='TUNE' and row['exact_selected_policy_EC'] and not row['engineering_only'] for row in curves)
    assert not (workflow/'predictions'/cfg['name']/'TEST/COMPLETE.json').exists()
    best=max(curves,key=lambda row:(row['ePDMS'],-row['epoch']))
    weights=workflow/'scorers'/cfg['name']/'formal'/f'epoch{best["epoch"]}/weights.pt'
    save(workflow/'F_FROZEN_SELECTION.json',dict(status='FROZEN_B21_F_BY_COMPLETE_TUNE_ONLY',time=stamp(),
        epoch=best['epoch'],TUNE_ePDMS=best['ePDMS'],weights=ref(weights),uses_TEST=False,
        rule='highest official full-population five-noise ePDMS; exact ties earlier epoch',
        all_required_TUNE=summary['rows'],all_curves_complete=True,choice_fixed_S0_S4=True))
    # Reuse the already generated TUNE decisions, while final TRAIN/TEST score
    # only this now-frozen checkpoint. This is a manifest subset, no new model.
    source=workflow/'F_choices/TUNE/formal/COMPLETE.json';choices=read(source)
    selected=[row for row in choices['rows'] if row['epoch']==best['epoch']];assert len(selected)==1
    save(workflow/'F_choices/TUNE/frozen/COMPLETE.json',dict(choices,rows=selected,source=ref(source),
        frozen_selection=ref(workflow/'F_FROZEN_SELECTION.json')))
    print('B21_F_FROZEN_BY_COMPLETE_TUNE',cfg['name'],best['epoch'],best['ePDMS'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args())
