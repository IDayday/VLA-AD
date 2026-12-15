"""Expose each probe's manifests and predictions in the frozen scorer's work/ layout."""
from cohorts import TASK
for phase in ('frequency','interpolation','navigation'):
    root=TASK/'work'/phase
    target=root/'work'
    target.mkdir(exist_ok=True)
    for stage in ('smoke','dev','holdout'):
        if not (root/(stage+'.json')).exists():
            continue
        (root/stage).mkdir(exist_ok=True)
        for name in (stage,stage+'.json'):
            link=target/name
            if not link.is_symlink():
                link.symlink_to('../'+name,target_is_directory=name==stage)
