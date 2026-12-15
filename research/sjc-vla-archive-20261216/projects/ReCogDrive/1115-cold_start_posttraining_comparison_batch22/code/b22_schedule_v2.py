"""Pilot unchanged; declared budget prefix followed by two low-LR windows."""
from b22_schedule_v1 import batches,lr_factor as prefix_factor

def lr_factor(cfg,update):
    if cfg['search_only'] or update<cfg['schedule_updates']:return prefix_factor(cfg,update)
    offset=update-cfg['schedule_updates']
    # Same model/Adam moments/RNG; three epochs at 3% initial LR, then 1%.
    return .03 if offset<3*cfg['updates_per_epoch'] else .01
