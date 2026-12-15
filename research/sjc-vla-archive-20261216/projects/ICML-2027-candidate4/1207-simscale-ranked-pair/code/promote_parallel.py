"""Upgrade only unclaimed closed-loop shards after a passed concurrency probe."""
import argparse
from dataclasses import replace
import fcntl

import portfolio as pool


def promote(phase):
    root=pool.HOME/'records'
    registry=root/'assignments.json'
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assignments=pool.read(registry)
        for study in pool.next_studies():
            prior=assignments.get(study.suffix)
            if not prior or not prior['new']:
                continue
            if ((phase=='alpa' and study.start!='alpa_parallel.sh')
                    or (phase=='navsafe' and study.start!='navsafe_parallel.py')):
                continue
            name, job=prior['id'],prior['job']
            if '-parallel-' in name or pool.task_state(name,pool.REPLACEMENT)!='QUEUED':
                continue
            source=pool.REPLACEMENT/'tasks'/(name+'.json')
            lease=pool.REPLACEMENT/'claims'/name
            try:
                lease.mkdir()
            except FileExistsError:
                continue
            try:
                if not source.is_file() or (pool.REPLACEMENT/'results'/source.name).exists():
                    continue
                archived=root/'transferred'/source.name
                if archived.exists():
                    raise ValueError(f'An existing task transfer already covers {name}')
                source.rename(archived)
                try:
                    new=pool.submit(replace(study,suffix=study.suffix+'-parallel'),job,replacement=True)
                except Exception:
                    archived.rename(source)
                    raise
                assignments[study.suffix]={**prior,'id':new}
                pool.write(registry,assignments)
            finally:
                lease.rmdir()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('alpa','navsafe'))
    promote(parser.parse_args().phase)
