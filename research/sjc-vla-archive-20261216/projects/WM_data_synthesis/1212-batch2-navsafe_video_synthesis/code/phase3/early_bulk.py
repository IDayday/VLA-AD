"""Reproducible small acceptance sample from completed formal episodes on both nodes."""
import argparse,subprocess
from common import *
from batch_edits import freeze
from collections import defaultdict
DEPLOY=ROOT/'dlc-run'
def main():
    p=argparse.ArgumentParser();p.add_argument('--per-shard',type=int,default=8);a=p.parse_args()
    base=DEPLOY/'early-bulk'
    plan=read(Path(read(DEPLOY/'schedule.json')['formal_plan']))
    base.mkdir(exist_ok=True)
    if not (base/'plan.json').exists():
        selected=[];nodes=[]
        for i,node in enumerate(plan['nodes']):
            run=Path(node['run'])
            done=[r for r in lines(node['manifest']) if (run/'episodes'/r['sample_id']/'complete.json').is_file()]
            # Hash order avoids manual source selection. Prefer different cities
            # through the existing city-balanced input list.
            done.sort(key=lambda r:hashlib.sha256((r['sample_id']+'early-1212').encode()).hexdigest())
            if len(done)<a.per_shard:raise ValueError('Not enough committed output from node '+str(i))
            keep=done[:a.per_shard]
            selected.extend(keep)
            file=base/f'node-{i:02d}.jsonl';freeze(file,keep)
            nodes.append(dict(node,manifest=str(file),sha256=digest(file),episodes=len(keep),
                cameras=sum(len(e['cameras']) for e in keep)))
        save_json(base/'plan.json',dict(plan,nodes=nodes,episodes=len(selected),cameras=sum(n['cameras'] for n in nodes)))
    if not (base/'loader.json').exists():
        subprocess.run(['bash','code/run.sh','batch_edits','collect',str(base/'plan.json'),'--package','--workers','3'],cwd=TASK,check=True)
    if not (base/'semantic.json').exists():
        subprocess.run(['bash','code/run.sh','phase3/semantic_check',str(base/'labels.json'),str(base/'collected'),str(base/'semantic.json'),
            '--threads','4'],cwd=TASK,check=True)
    assembled=read(base/'train/index/assembly.json');decoded=read(base/'loader.json')
    expected=read(base/'plan.json')
    if assembled['accepted']!=expected['episodes'] or decoded['count']!=expected['episodes']:raise ValueError('Early batch mismatch')
    sem=read(base/'semantic.json')
    cases=read(base/'labels.json')
    summary=dict(status='AUTOMATIC_SAMPLE_READY_FOR_REVIEW',episodes=len(cases),cameras=expected['cameras'],
        categories=Counter(r['event']['kind'] for r in cases),cities=Counter(r['map'] for r in cases),
        source_sha256=digest(base/'labels.json'),semantics=sem['counts'],loader=decoded['status'],assembly=assembled['status'],
        sample_ids=[c['sample_id'] for c in cases],representative_of='committed early outputs only, not the full 4074')
    save_json(base/'summary.json',summary)
    print('EARLY_SAMPLE',summary)
if __name__=='__main__':main()

