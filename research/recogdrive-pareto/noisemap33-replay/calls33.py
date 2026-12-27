"""Raw execution-call accounting, independent of scores and semantic outcomes."""
import json
import os
from pathlib import Path
import time
from itertools import count

import numpy as np
from io33 import retry_io
from panels import output

_started=time.time_ns()
_sequence=count()


def event(context, **counts):
    if context is None:
        return
    folder=output()/'private'/'calls'/context['job']
    folder.mkdir(parents=True,exist_ok=True)
    row=dict(position=int(context['position']),time=time.time(),sequence=next(_sequence),**counts)
    def append():
        with (folder/(str(os.getpid())+'-'+str(_started)+'.jsonl')).open('a') as f:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    retry_io(append)


def totals():
    """Count returned requests and persisted rows, never compute policy metrics."""
    positions={}
    def item(job,pos):
        return positions.setdefault((job,int(pos)),dict(generated=0,scored=0,
                         generation_attempts=0,simulation_attempts=0,batch_returns=0,
                         persisted=0,scheduled=0))
    for folder in (output()/'private'/'calls').glob('*'):
        for path in folder.glob('*.jsonl'):
            text=retry_io(path.read_text)
            seen=set()
            for line in text.splitlines():
                try:
                    row=json.loads(line)
                except ValueError:
                    continue
                if 'sequence' in row:
                    if row['sequence'] in seen:
                        continue
                    seen.add(row['sequence'])
                obj=item(folder.name,row['position'])
                for key in ('generated','scored','generation_attempts','simulation_attempts','batch_returns'):
                    obj[key]+=row.get(key,0)
                obj['scheduled']=max(obj['scheduled'],row.get('scheduled',0))
    for panel in ('dev','extra'):
        for kind in ('live','fresh','semantic'):
            for arm_folder in (output()/'private'/panel/kind).glob('*'):
                for epoch_folder in arm_folder.glob('epoch*'):
                    job=f'{kind}-{panel}-{arm_folder.name}-{epoch_folder.name[5:]}'
                    for path in epoch_folder.glob('*.npz'):
                        if not path.stem.isdigit():
                            continue
                        def length():
                            with np.load(path,allow_pickle=False) as z:
                                return len(z['y'])
                        obj=item(job,int(path.stem))
                        obj['persisted']=retry_io(length)
    jobs={}
    for (job,_),row in positions.items():
        obj=jobs.setdefault(job,dict(generated=0,scored=0,persisted_trajectories=0,
                  generation_attempts=0,simulation_attempts=0,simulator_batches=0,
                  recorded_generation_retry_returns=0,recorded_simulation_retry_returns=0))
        expected=max(row['scheduled'],row['persisted'])
        obj['generated']+=max(row['generated'],row['persisted'])
        obj['scored']+=max(row['scored'],row['persisted'])
        obj['persisted_trajectories']+=row['persisted']
        obj['generation_attempts']+=max(row['generation_attempts'],row['persisted'])
        obj['simulation_attempts']+=max(row['simulation_attempts'],row['persisted'])
        obj['simulator_batches']+=max(row['batch_returns'],int(row['persisted']>0))
        obj['recorded_generation_retry_returns']+=max(0,row['generated']-expected)
        obj['recorded_simulation_retry_returns']+=max(0,row['scored']-expected)
    keys=next(iter(jobs.values())).keys() if jobs else ('generated','scored','persisted_trajectories',
          'generation_attempts','simulation_attempts','simulator_batches',
          'recorded_generation_retry_returns','recorded_simulation_retry_returns')
    return dict(units='trajectory requests; simulator_batches counts batched simulator invocations',
                accounting='returned-call events, with persisted successful rows covering the initial uninstrumented prefix; logical job calls are separate',
                totals={key:sum(v[key] for v in jobs.values()) for key in keys},jobs=jobs)
