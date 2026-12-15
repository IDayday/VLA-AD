"""Replace unclaimed task versions to add training admission gates, preserving priority."""
import datetime,subprocess,time
from copy import deepcopy
from common import *
import sys
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool,read as public_read,sha
from poollib.queue import submit as public_submit

DEPENDENCIES=['edge1214-drivor-b2-formal-g5','edge1214-drivor-b2-formal-g2v2']
def main():
    deploy=ROOT/'dlc-run';schedule=read(deploy/'schedule.json');oldplan=read(Path(schedule['formal_plan']))
    oldroot=Path(schedule['formal_plan']).parent;qa=read(oldroot/'quality-tasks.json')
    pool=Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    specs={ident:public_read(pool.path/'tasks'/(ident+'.json')) for ident in schedule['ids']+qa['ids']}
    for ident in specs:
        if any((pool.path/d/name).exists() for d,name in [('claims',ident),('results',ident+'.json'),('invalid',ident+'.json')]):
            raise ValueError('Task is no longer unclaimed: '+ident)
    training=[]
    for ident in DEPENDENCIES:
        spec=public_read(pool.path/'tasks'/(ident+'.json'))
        if 'train16' not in spec['argv']:raise ValueError('Dependency is not a training task')
        training.append(dict(id=ident,sha256=sha(pool.path/'tasks'/(ident+'.json')),argv=spec['argv']))
    for spec in specs.values():
        if spec['priority']!=101:raise ValueError('Unexpected priority')
        for file,signature in spec['code_files'].items():
            if sha(pool.resolve(file))!=signature:raise ValueError('Scientific code changed '+file)
    tag=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')
    dest=oldroot/('training-gate-'+tag);dest.mkdir();(dest/'withdrawn').mkdir()
    save_json(dest/'before.json',dict(schedule=schedule,tasks=specs,training=training))
    budget=digest(REC/'video-budget.json')
    plan=deepcopy(oldplan);mapping={};new_gpu=[]
    for index,node in enumerate(plan['nodes']):
        old=oldplan['nodes'][index];newid=old['id']+'-gate'+tag
        manifest=dest/f'node-{index:03d}.jsonl';manifest.write_bytes(Path(old['manifest']).read_bytes())
        if digest(manifest)!=old['sha256']:raise ValueError('Input changed')
        run=dest/f'node-{index:03d}'
        def replace(value):
            replacements={old['id']:newid,old['manifest']:str(manifest),old['run']:str(run)}
            return replacements.get(value,value)
        node.update(id=newid,manifest=str(manifest),run=str(run),worker_argv=[replace(x) for x in old['worker_argv']])
        args=[replace(x) for x in old['pool_argv']];split=args.index('--')
        node['pool_argv']=args[:split]+[x for dep in DEPENDENCIES for x in ['--after',dep]]+['--',*node['worker_argv']]
        mapping[old['id']]=node;new_gpu.append(newid)
    plan['admission_after']=DEPENDENCIES;save_json(dest/'plan.json',plan)
    full=read(oldroot/'collect.json');full['nodes']=[mapping.get(n['id'],n) for n in full['nodes']]
    save_json(dest/'collect.json',full);save_json(dest/'checkpoint.json',read(oldroot/'checkpoint.json'))
    qa_paths=[]
    for i,file in enumerate(read(oldroot/'quality-plans.json')):
        cohort=read(Path(file));cohort['nodes']=[mapping.get(n['id'],n) for n in cohort['nodes']]
        out=dest/f'qa-plan-{i:02d}.json';save_json(out,cohort);qa_paths.append(str(out))
    save_json(dest/'quality-plans.json',qa_paths)
    # Remove only our unclaimed specifications. Preserve originals for audit.
    # CPU specs are dependency-blocked; withdraw them before their GPU parents.
    for ident in qa['ids']+schedule['ids']:
        if (pool.path/'claims'/ident).exists():raise ValueError('Task claimed during cutover '+ident)
        (pool.path/'tasks'/(ident+'.json')).rename(dest/'withdrawn'/(ident+'.json'))
        pool.event('WITHDRAWN_FOR_DEPENDENCY_GATE',ident,'User requested both current G5 and G2v2 training completion; preserve priority 101')
    time.sleep(20)
    for ident in specs:
        if (pool.path/'claims'/ident).exists():raise ValueError('Late claim detected; inspect before replacement '+ident)
    def publish(old,ident,argv,paths,after):
        r=public_submit(pool,argv,old['resources']['cpus'],old['resources']['memory_gb'],gpus=old['resources']['gpus'],
            ident=ident,group=old['group'],priority=old['priority'],cwd=old['cwd'],environment=old['environment'],
            after=after,requires_status=old['requires_status'],labels=old['labels'],required_paths=paths,
            code_files=list(old['code_files']),exclusive=old['exclusive'],stall_seconds=old.get('stall_seconds'),
            timeout_seconds=old.get('timeout_seconds'),allow_idle_fill=old.get('allow_idle_fill',True))
        if r['priority']!=old['priority'] or r['resources']!=old['resources'] or r['code_files']!=old['code_files']:
            raise ValueError('Something besides admission/task identity changed')
        save_json(dest/'submissions'/(ident+'.json'),dict(id=ident,submitted=True,after=after,priority=r['priority'],resources=r['resources']))
        return r
    for old,node in zip(oldplan['nodes'],plan['nodes']):
        spec=specs[old['id']]
        changes={pool.portable(old['manifest']):pool.portable(node['manifest']),
                 pool.portable(old['run']):pool.portable(node['run'])}
        publish(spec,node['id'],[changes.get(x,x) for x in spec['argv']],
            [changes.get(x,x) for x in spec['required_paths']],list(dict.fromkeys(spec['after']+DEPENDENCIES)))
    new_qa=[]
    for old_ident,node in zip(qa['ids'],plan['nodes']):
        ident=node['id']+'-cpu-qa';spec=specs[old_ident]
        after=[mapping[d]['id'] if d in mapping else d for d in spec['after']]
        publish(spec,ident,spec['argv'],spec['required_paths'],after);new_qa.append(ident)
    save_json(dest/'submitted.json',dict(group=plan['group'],submitted=True,ids=new_gpu,admission_after=DEPENDENCIES))
    save_json(dest/'quality-tasks.json',dict(ids=new_qa,after=new_gpu,cohort_sizes=qa['cohort_sizes']))
    schedule.update(status='WAITING_TRAINING_DEPENDENCIES',queue_state='WAITING_DEPENDENCY',formal_plan=str(dest/'plan.json'),
        previous_checkpoint=str(dest/'checkpoint.json'),collection=str(dest/'collect.json'),ids=new_gpu,
        admission_after=DEPENDENCIES,priority=101,previous_task_ids=list(specs))
    save_json(deploy/'schedule.json',schedule);save_json(dest/'schedule.json',schedule)
    (deploy/'latest-low-path.txt').write_text(str(dest)+'\n')
    if digest(REC/'video-budget.json')!=budget:raise ValueError('Render budget unexpectedly changed')
    for item in training:
        if sha(pool.path/'tasks'/(item['id']+'.json'))!=item['sha256']:raise ValueError('Training specification changed')
    save_json(dest/'change-receipt.json',dict(status='DEPENDENCIES_ADDED_PRIORITY_UNCHANGED',priority=101,
        gpu_shards=2,gpus_each=16,admission_after=DEPENDENCIES,render_budget_unchanged=True,
        source_manifests_unchanged=True,previous_root=str(oldroot),current_root=str(dest)))
    print('DEPENDENCY_GATE_ADDED',new_gpu,'PRIORITY',101,'AFTER',DEPENDENCIES,flush=True)
if __name__=='__main__':main()
