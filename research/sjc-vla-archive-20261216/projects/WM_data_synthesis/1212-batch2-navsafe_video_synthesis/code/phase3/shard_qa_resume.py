"""Validate a complete scientific cohort spanning sealed checkpoints and continuation shards."""
import argparse,subprocess,sys,time,re
from collections import defaultdict
from common import *
from batch_edits import collect
from camera import sha
DEPLOY=ROOT/'dlc-run'
def progress(n,total,phase):
    if 'COMPUTE_POOL_RUN_DIR' not in __import__('os').environ:return
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.monitor import progress as public
    public(n,total,phase)
def run(*args):
    command=['bash','code/run.sh',*map(str,args)]
    if args[0]!='build_training':
        subprocess.run(command,cwd=TASK,check=True)
        return
    out=Path(args[3]);log=out.parent/'assembly.log'
    total=len(read(args[1]))
    with log.open('a') as output:
        child=subprocess.Popen(command,cwd=TASK,stdout=output,stderr=output)
        while child.poll() is None:
            checked=min(total,len(list((out/'index/checks').glob('*.json'))))
            progress(checked,total,'assemble')
            time.sleep(20)
    if child.returncode:raise subprocess.CalledProcessError(child.returncode,command)
    progress(len(list((out/'index/checks').glob('*.json'))),total,'assemble')
def main():
    p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('--workers',default=8,type=int)
    a=p.parse_args()
    continuation=Path(read(DEPLOY/'schedule.json')['previous_checkpoint']).parent
    original=read(Path(read(continuation/'quality-plans.json')[a.index]))
    root=continuation/'quality'/f'shard-{a.index:02d}'
    root.mkdir(exist_ok=True,parents=True)
    items=[r for node in original['nodes'] for r in lines(node['manifest'])]
    chosen={r['sample_id'] for r in items}
    if len(chosen)!=len(items):raise ValueError('Duplicate checkpoint/continuation coverage')
    plan=original
    save_json(root/'plan.json',plan)
    progress(0,len(items),'verify_renders')
    collect(argparse.Namespace(plan=root/'plan.json',package=False,workers=a.workers))
    if read(root/'collection.json')['status']!='PASS':raise ValueError('Rendered shard incomplete')
    variants=defaultdict(dict)
    for ep in items:
        for cam in ep['cameras']:
            for obj in cam['objects']:
                if 'variant' in obj:
                    prior=variants[ep['sample_id']].setdefault(obj['track_id'],obj['variant'])
                    if prior!=obj['variant']:raise ValueError('Cross-view appearance changed')
    cases=[dict(r,appearance_variants=variants[r['sample_id']]) for r in read(Path(original['preflight'])/'scenes-for-training.json') if r['sample_id'] in chosen]
    if len(cases)!=len(items):raise ValueError('Labels missing')
    save_json(root/'labels.json',cases)
    progress(len(items),len(items),'verify_renders')
    if not (root/'train/index/assembly.json').exists():
        progress(0,1,'assemble_start')
        run('build_training',root/'labels.json',root/'collected',root/'train','--workers',a.workers)
    assembly=read(root/'train/index/assembly.json')
    if assembly['accepted']<1:raise ValueError('No usable training samples')
    progress(1,1,'assemble_done')
    if not (root/'loader.json').exists():
        progress(0,1,'decoder')
        run('verify_index',root/'train/index',root/'loader.json','--workers',min(4,a.workers))
    progress(1,1,'decoder')
    if not (root/'semantic.json').exists():
        progress(0,1,'semantic_start')
        run('phase3/semantic_check',root/'labels.json',root/'collected',root/'semantic.json','--threads',max(1,a.workers-2))
    progress(1,1,'semantic_done')
    semantics=read(root/'semantic.json')
    if semantics['selection_sha256']!=digest(root/'labels.json'):raise ValueError('Wrong triage cohort')
    usable={r['sample_id'] for r in read(root/'train/index/manifest.json')}
    no_alert=[r['sample_id'] for r in semantics['items'] if r['status']=='NO_ALERT' and r['sample_id'] in usable]
    save_json(root/'no-alert.json',no_alert)
    by_code=defaultdict(Counter)
    for row in semantics['items']:by_code[row['sample_id'].split('-')[0]+'-'+row['sample_id'].split('-')[1]][row['status']]+=1
    flagged=sum(x['status']!='NO_ALERT' for x in semantics['items'])
    receipt=dict(status='NEEDS_REVIEW' if flagged or assembly['rejected'] else 'AUTOMATIC_CHECKS_PASS',
        input=len(items),assembled=assembly['accepted'],rejected=assembly['rejected'],triage=semantics['counts'],
        no_alert=len(no_alert),by_code=by_code,trained=False,loader=read(root/'loader.json')['status'])
    save_json(root/'quality.json',receipt)
    print('SHARD_QUALITY',a.index,receipt,flush=True)
if __name__=='__main__':main()

