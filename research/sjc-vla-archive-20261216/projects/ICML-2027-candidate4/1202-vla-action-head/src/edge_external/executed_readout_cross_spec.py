"""Shared definitions for the same-observation two-reference comparison."""

from pathlib import Path

TASK = Path(__file__).resolve().parents[2]
ROOT = TASK/'runtime/edge-external/executed-readout-cross'
PRIOR = TASK/'runtime/edge-external/executed-readout-training'
NAV = ROOT/'official/TEST'
WOD = ROOT/'WOD'
ENTRY = Path(__file__).with_name('executed_readout_cross_actor.py')
LOCK = ROOT/'frozen-policy.json'
LABELS = ('teacher','recorded')
CELLS = ('RR','RE','ER','EE')
ADDED = ('RE','ER')
ARMS = tuple(f'cross-{label}-{cell.lower()}' for label in LABELS for cell in CELLS)
CROSS = tuple(f'cross-{label}-{cell.lower()}' for label in LABELS for cell in ADDED)
CONTROLS = {f'cross-{label}-{cell}':f'executed-loss-{label}-{end}'
            for label in LABELS for cell,end in (('rr','reference'),('ee','executed'))}


def effects(y):
    r, re, er, e = [y[k] for k in CELLS]
    return {'sel_changes_at_reference_pullback':er-r, 'pullback_changes_at_reference_selector':re-r,
            'sel_changes_at_executed_pullback':e-re, 'pullback_changes_at_executed_selector':e-er,
            'interaction':e-re-er+r, 'joint_change':e-r}
