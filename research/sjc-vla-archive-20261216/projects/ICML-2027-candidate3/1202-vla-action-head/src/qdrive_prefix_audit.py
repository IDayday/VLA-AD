"""Recheck NAVHARD's four causal frames across the three released camera views."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qdrive_prefix_inputs import BATCH, STAGED, activate, load
from vlm_extract import checked_document,file_digest


def audit(output,workers):
    activate()
    from nav_input import observations

    rows=load(STAGED/'NAVHARD.json')['rows']
    groups=defaultdict(list)
    for row in rows:
        groups[row['raw_path']].append(row)

    def probe(cases):
        counts=Counter()
        problems={}
        for row in cases:
            try:
                history,times,cameras,selected,regular=observations(row)
                if len(history)!=4 or len(cameras)!=3 or any(len(paths)!=4 for paths in cameras.values()):
                    raise ValueError('Wrong native history observation shape')
                if max(times[selected])>times[-1]:
                    raise ValueError('Camera sample beyond the current time')
                for paths in cameras.values():
                    for name in paths:
                        if Path(name).stat().st_size<=0:
                            raise FileNotFoundError(name)
                counts.update({'rows':1,'paths':12,'synthetic' if row['synthetic'] else 'original':1,
                               'gap':int(not regular)})
            except (KeyError,ValueError,OSError) as error:
                problems[row['token']]=str(error)
        return counts,problems

    result=Counter()
    errors={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for counts,problems in pool.map(probe,groups.values()):
            result.update(counts)
            errors.update(problems)
    older=BATCH/'work/preflight-final/input-audit.json'
    prior=load(older)
    checked_document(output,{'status':'PASS_NATIVE_NAVHARD_CAMERA_HISTORY' if not errors else 'FAIL',
        'counts':dict(result),'failures':errors,
        'prior_all_splits_audit':{'path':str(older),'sha256':file_digest(older),'queries':prior['queries'],
                                  'paths':prior['path_checks'],'failures':len(prior['issues']),
                                  'clock_gap_queries':len(prior['timestamp_gap_queries'])}})
    if errors or result['rows']!=5912 or result['paths']!=70944:
        raise ValueError('Incomplete NAVHARD camera history')
    print(dict(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    audit(a.output,a.workers)
