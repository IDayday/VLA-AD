"""Inspect task-owned rank logs so a failed rank cannot hide behind other ranks' progress."""
import hashlib,time,json
from pathlib import Path
TASK=Path(__file__).resolve().parents[2]
BASE=TASK/'work/phase3/dlc-run'
def inspect(tasks):
    from poollib.common import read
    schedule=read(BASE/'schedule.json')
    manifest=read(Path(schedule['formal_plan']))
    mapping={n['id']:Path(n['run']) for n in manifest['nodes']}
    handled=read(BASE/'handled-rank-alerts.json') if (BASE/'handled-rank-alerts.json').exists() else []
    handled=set(handled)
    errors=[]
    for task in tasks:
        if task['status']!='RUNNING' or task['id'] not in mapping:continue
        folder=mapping[task['id']]
        files=list(folder.glob('rank-*.log'))
        elapsed=task.get('elapsed_seconds',0.)
        if elapsed>600 and len(files)!=16:
            errors.append(dict(code='RANKS_NOT_LAUNCHED',subject=task['id'],count=len(files)))
        for file in files:
            try:
                stat=file.stat()
                with file.open('rb') as f:
                    f.seek(max(0,stat.st_size-2500));tail=f.read().decode('utf8','replace')
            except OSError:
                continue
            for line in tail.splitlines():
                if not any(token in line for token in ['EPISODE_FAILED','Traceback (most recent call last)','RuntimeError:']):continue
                fingerprint=hashlib.sha256((str(file)+line).encode()).hexdigest()
                if fingerprint not in handled:
                    errors.append(dict(code='RANK_RENDER_ERROR',subject=task['id'],rank=file.stem,
                        evidence=line[-500:],fingerprint=fingerprint))
            failure=folder/(file.stem+'-failures.json')
            complete=folder/'episodes'
            if failure.is_file():
                failures=read(failure)
                if not failures:continue
            elif elapsed>1800 and time.time()-stat.st_mtime>1800:
                fingerprint=hashlib.sha256((str(file)+'stalled').encode()).hexdigest()
                if fingerprint not in handled:
                    errors.append(dict(code='RANK_LOG_STALLED',subject=task['id'],rank=file.stem,
                        last_write_age=time.time()-stat.st_mtime,fingerprint=fingerprint))
    return errors

