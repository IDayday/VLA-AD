"""Foreground watch of the first real updates. Keep pool exits and model evidence distinct."""
from pathlib import Path
import time
from status import status
task=Path(__file__).resolve().parents[1]
previous=None
while True:
    snap=status()
    view=[(g['group'],g['node_status'],g['progress'].get('step'),g.get('pool_result')) for g in snap['groups']]
    if view!=previous: print(snap['time_utc'],view,flush=True); previous=view
    if any(g['pool_result'] in ('FAILED','INVALID') for g in snap['groups']): raise SystemExit(2)
    if all(g.get('verified_parameter_change') and g.get('last_training_log') for g in snap['groups']) and len(view)==4: break
    time.sleep(15)
