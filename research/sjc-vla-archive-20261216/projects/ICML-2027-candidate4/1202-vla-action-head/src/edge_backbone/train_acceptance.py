"""Publish independent full-TRAIN acceptance when all committed Edge blocks exist."""

from time import sleep
from types import SimpleNamespace

from extract import RUNTIME, digest, plan_binding, read, save, verify


def main():
    pending = ['release', 'sft-g2']
    while pending:
        for variant in list(pending):
            root = RUNTIME / f'{variant}-formal'
            plan = RUNTIME / f'{variant}-formal-priority-plans'
            source = plan / 'TRAIN/plan.json'
            info = plan_binding(source)
            if info['count'] != 85813:
                raise RuntimeError(f'{variant} TRAIN coverage differs from the project population')
            target = root / 'train-ready.json'
            output = root / 'TRAIN/complete.json'
            record = dict(status='accepted', variant=variant, split='TRAIN', count=info['count'],
                          chunks=len(info['chunks']), plan_sha256=digest(source))
            if target.is_file():
                if read(target) != dict(record, split_acceptance_sha256=digest(output)):
                    raise RuntimeError(f'{variant} TRAIN acceptance receipt changed')
                pending.remove(variant)
                continue
            if not all((root / 'TRAIN' / c['name'] / 'complete.json').is_file() for c in info['chunks']):
                continue
            verify(SimpleNamespace(plans=plan, output=root, splits=['TRAIN'], devices=16))
            save(target, dict(record, split_acceptance_sha256=digest(output)))
            print(target, flush=True)
            pending.remove(variant)
        if pending:
            sleep(30)


if __name__ == '__main__':
    main()
