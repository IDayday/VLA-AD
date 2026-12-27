"""Copy completed, fixed aggregate jobs and technical status only."""
from pathlib import Path
import re
import shutil
import os

from panels import output

def stage():
    dest=Path(__file__).resolve().parent.parent/'noisemap33-results'
    dest.mkdir(exist_ok=True)
    # The only filenames accepted are produced by jobs.py. Do not walk private/.
    accept=r'(?:sample|loss|swaps|live|fresh|semantic|packet)-(?:dev|extra)-(?:D0|[A-F]|all)-(?:00|05|10|15|20)\.json\.gz'
    for job in (output()/'public').glob('*.json.gz'):
        if not re.fullmatch(accept,job.name):
            continue
        target=dest/'data'/job.name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            continue
        tmp=target.with_suffix('.part')
        shutil.copyfile(job,tmp)
        tmp.replace(target)
    # Strip timestamps so unchanged poll intervals never cause commits.
    import json
    from panels import save_json
    for src in (output()/'state').glob('*.json'):
        if re.fullmatch(r'(?:cache|device|packet)-[a-zA-Z0-9_\-]+\.json',src.name):
            state=json.loads(src.read_text())
            save_json(dest/'jobs'/src.name,{k:state[k] for k in
                      ('worker','mode','finished','running','waiting','failed')})
    print('R33 aggregate export complete',flush=True)

if __name__=='__main__':
    os.umask(0o077)
    stage()
