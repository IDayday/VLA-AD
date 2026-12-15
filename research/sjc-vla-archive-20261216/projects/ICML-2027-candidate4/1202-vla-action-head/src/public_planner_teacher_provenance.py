"""Write exact token/recording provenance and inspect the author checkpoint callbacks."""
import argparse
from pathlib import Path

import numpy as np

from public_planner_teacher import (AMBIGUOUS, CONFIG, COPIES, CORPUS, RELEASES, ROOT,
                                    UPSTREAM_COMMIT, identity, package_runtime, read,
                                    restore_split, sha, stamp, write)


def registered_membership(out):
    import yaml
    lookup = CONFIG/'training/default_train_val_test_log_split.yaml'
    upstream = yaml.load(lookup.read_bytes(),Loader=yaml.CSafeLoader)
    columns = ('token','log','session')
    vectors = {name:[] for name in (*columns,'project_split','author_split')}
    for split in ('TRAIN','TUNE'):
        current = {name:np.load(CORPUS/split/f'{name}.npy',allow_pickle=False).astype(str)
                   for name in columns}
        n = len(current['log'])
        by_author = np.full(n,'',dtype='<U5')
        for stage in ('train','val'):
            by_author[np.isin(current['log'],upstream[f'{stage}_logs'])] = stage
        if np.any(by_author==''):
            raise ValueError('Unresolved author membership')
        for k,v in {**current,'project_split':np.repeat(split,n),'author_split':by_author}.items():
            vectors[k].append(v)
    data = {k:np.concatenate(v) for k,v in vectors.items()}
    author_rec = set(data['session'][data['author_split']=='train'])
    val_rec = set(data['session'][data['author_split']=='val'])
    p = (data['author_split']=='val')&(data['project_split']=='TUNE')
    tune_val_rec = set(data['session'][p])
    if len(author_rec)!=101 or len(tune_val_rec)!=16 or author_rec&val_rec or author_rec&tune_val_rec:
        raise ValueError('Author val recordings and independent subsets were not reproduced')
    if out.exists():
        with np.load(out,allow_pickle=False) as file:
            if set(file.files)!=set(data) or any(not np.array_equal(file[k],data[k]) for k in data):
                raise ValueError('Existing crosswalk changed')
    else:
        with out.open('xb') as f:
            np.savez_compressed(f,**data)
    return {'archive_path':str(out),'archive_sha256':sha(out),'columns':list(data),
            'rows':len(data['token']),'TUNE_held_out_from_author_gradients':int(p.sum()),
            'TUNE_held_out_from_author_gradients_recordings':sorted(tune_val_rec),
            'upstream_gradient_recordings':len(author_rec),'upstream_validation_recordings':len(val_rec),
            'tune_val_overlap_with_upstream_gradient_recordings':sorted(author_rec&tune_val_rec)}


def callback_evidence(path):
    import torch
    obj = torch.load(path,map_location='cpu',weights_only=True)
    epoch,step = obj['epoch'],obj['global_step']
    by_monitor = {c.get('monitor'):c for c in obj['callbacks'].values()}
    val = by_monitor['val/score_epoch']
    export_names = {str(monitor or 'periodic'):Path(c['best_model_path']).name for monitor,c in by_monitor.items()}
    marker = f'epoch={epoch}-step={step}.ckpt'
    return {'published_lightning_epoch_zero_based':epoch,'published_optimizer_step':step,
            'validation_monitor':val['monitor'],'validation_monitor_has_value':val['best_model_score'] is not None,
            'recorded_filenames_by_callback':export_names,
            'published_step_matches_best_val_snapshot':export_names['val/score_epoch']==f'best-{marker}',
            'published_step_matches_periodic_snapshot':export_names['periodic']==marker,
            'training_run_descriptor':Path(val['best_model_path']).parts[-6],
            'training_run_date_label':Path(val['best_model_path']).parts[-5]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--membership',type=Path,required=True)
    a=p.parse_args()
    if not a.membership.resolve().is_relative_to(ROOT):
        raise ValueError('Keep the token crosswalk in the project runtime')
    package_runtime()
    audit=read(a.audit)
    if (audit['status']!='BLOCK_CURRENT_PROJECT_TUNE' or audit['upstream_source_commit']!=UPSTREAM_COMMIT
            or audit['splits']!=restore_split()):
        raise ValueError('Current author/project identity differs from the original split audit')
    assets={}
    for version,meta in RELEASES.items():
        source=ROOT/meta[0]
        identity(source,meta)
        assets[version]=callback_evidence(source)
    identity(COPIES[0],AMBIGUOUS)
    assets['local_25epochs']=callback_evidence(COPIES[0])
    write(a.out,{'status':'AUTHOR_VALIDATION_VISIBLE_NOT_INDEPENDENT',
       'version':UPSTREAM_COMMIT,'checkpoint_validation_history':assets,'source_audit_sha256':sha(a.audit),
       'archive':registered_membership(a.membership),
       'tune_labels_or_results_read':False,'test_inputs_read':False,'created_utc':stamp()})


if __name__=='__main__':
    main()
