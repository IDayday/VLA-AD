"""Prepare immutable node manifests without submitting to the shared pool."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

from geometry import save_json
from prepare_inputs import TASK


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('camera_manifest',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--clips-per-node',type=int,default=112)
    args=parser.parse_args()
    if args.clips_per_node<16:
        raise ValueError('A formal node shard should be at least one clip per PPU')
    ranking=json.loads((TASK/'inputs/navsafe-ranking.json').read_text())['ranking']
    rank={item['category']:item['rank'] for item in ranking}
    grouped=defaultdict(list)
    for line in args.camera_manifest.open():
        row=json.loads(line)
        key,_=row['sample_id'].split('--')
        category,_=key.rsplit('-',1)
        grouped[category].append(row)
    rows=[r for category in sorted(grouped,key=rank.__getitem__) for r in grouped[category]]
    if not rows or len(rows)!=len({row['sample_id'] for row in rows}):
        raise ValueError('Expected a nonempty unique camera manifest')
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    plan=[]
    for start in range(0,len(rows),args.clips_per_node):
        shard=rows[start:start+args.clips_per_node]
        name=f'shard-{len(plan):04d}'
        source=output/f'{name}.jsonl'
        payload=''.join(json.dumps(row)+'\n' for row in shard)
        if source.exists() and source.read_text()!=payload:
            raise ValueError(f'Refusing to replace existing node manifest: {source}')
        source.write_text(payload)
        with source.open('rb') as stream:
            digest=file_digest(stream,'sha256').hexdigest()
        plan.append(dict(shard=name,rows=len(shard),manifest_sha256=digest,
                         worker_argv=['bash','code/run.sh','render_node',str(source),str(output/name)],
                         queue_submitted=False))
    save_json(output/'plan.json',dict(status='READY_TO_REVIEW',camera_edits=len(rows),shards=plan))
    print(f'{len(rows)} camera edits in {len(plan)} node manifests',flush=True)


if __name__=='__main__':
    main()
