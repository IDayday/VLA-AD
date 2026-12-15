"""Collect valid finished camera receipts from independently assigned shards."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from camera import sha
from geometry import save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('plans',type=Path,nargs='+')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    ready=[]; pending=[]; total=0
    for source_plan in args.plans:
        plan=json.loads(source_plan.read_text())
        base=source_plan.resolve().parent
        total+=plan['camera_edits']
        for shard in plan['shards']:
            labels=base/f'{shard["shard"]}.jsonl'
            if sha(labels)!=shard['manifest_sha256']:
                raise ValueError(f'Camera manifest changed: {labels}')
            source=base/shard['shard']/'rendered'
            rows=[json.loads(line) for line in labels.open()]
            rank_digests=[sha256(''.join(json.dumps(row)+'\n' for row in rows[i::16]).encode()).hexdigest()
                          for i in range(16)]
            for i,row in enumerate(rows):
                key=row['sample_id']
                paths=(source/f'{key}.json',source/f'{key}.mp4',source/key)
                if not all(p.exists() for p in paths):
                    pending.append(key)
                    continue
                data=json.loads(paths[0].read_text())
                if (data['sample_id']!=key or sha(paths[1])!=data['video_sha256'] or
                        data['manifest_sha256']!=rank_digests[i%16]):
                    raise ValueError(f'Edited camera verification failed for {key}')
                for src in paths:
                    dest=output/src.name
                    if dest.exists():
                        if dest.resolve()!=src.resolve():
                            raise ValueError(f'Duplicate source for {dest}')
                    else:
                        dest.symlink_to(os.path.relpath(src,output),target_is_directory=src.is_dir())
                ready.append(key)
    if len(set(ready+pending))!=total or len(ready)+len(pending)!=total:
        raise ValueError('Prepared camera manifests did not cover the announced jobs')
    save_json(output/'collect.json',dict(status='PASS' if not pending else 'PARTIAL',
                                       plans=[str(path.resolve()) for path in args.plans],ready=ready,pending=pending))
    print(f'Rendering receipts {len(ready)}/{total}',flush=True)


if __name__=='__main__':
    main()
