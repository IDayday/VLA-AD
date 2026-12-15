"""Route the authorized conditional endpoint B to the first admitted replacement."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import expansion_dec07_node as nodes


HOME = nodes.TASK/'runtime/edge-target-explore/human-b-endpoint-control'
BOUNDED = nodes.TASK/'runtime/edge-target-explore/human-b-bounded-interpolation'
HARD = nodes.TASK/'runtime/edge-evening/hugsim/corrected_heading_v1/human-v2-e40-a00/full/complete.json'
CHOICE = nodes.ROOT/'endpoint-B-expansion.json'
RECEIPT = nodes.ROOT/'endpoint-B-dispatch.json'
SRC = nodes.TASK/'src/edge_target_explore'
MANAGER = Path(__file__).with_name('expansion_dec07.py')
PILOT = 'c4-dec07-human-endpoint-B-hug436'
REPORT = 'c4-dec07-human-endpoint-B-accepted'


def publish_task(job,name,program,cpus,mem,gpus,priority,code,after=(),inputs=(),arguments=()):
    spec = nodes.POOL/'tasks'/f'{name}.json'
    if spec.is_file():
        existing = nodes.read(spec)
        expected = ['run',job,str(program.relative_to(nodes.TASK)),*arguments]
        if (existing['group']!=nodes.GROUP or existing['resources']['gpus']!=gpus
                or existing['after']!=list(after) or existing['argv'][-len(expected):]!=expected):
            raise ValueError('Existing scoped task differs from the sealed dispatch')
        return
    command = [sys.executable,'-B',str(MANAGER),'submit','--id',name,'--job',job,'--program',str(program),
               '--cpus',str(cpus),'--memory',str(mem),'--gpus',str(gpus),'--priority',str(priority)]
    for item in code:
        command.extend(('--code',str(item)))
    for item in after:
        command.extend(('--after',item))
    for item in inputs:
        command.extend(('--require-input',str(item)))
    command.extend(('--',*arguments))
    result = subprocess.run(command,cwd=nodes.TASK,check=True,capture_output=True,text=True,timeout=65)
    return json.loads(result.stdout)


def older_endpoint():
    for path in (nodes.MAIN/'tasks').glob('c4-*.json'):
        task = nodes.read(path)
        if task['resources']['gpus']==16 and (
                'endpoint' in task['id'] or any('human_endpoint_hug.py' in x for x in task['argv'])):
            return task['id']
    return None


def tick(jobs):
    with (nodes.ROOT/'endpoint-dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if RECEIPT.is_file():
            return nodes.read(RECEIPT)
        if CHOICE.is_file():
            choice = nodes.read(CHOICE)
            job = choice['job']
            if job not in jobs:
                return {'status':'WAITING_FOR_ORIGINALLY_SELECTED_ADMITTED_HOST','job':job}
        else:
            already = older_endpoint()
            if already:
                return {'status':'PRESERVE_EXISTING_MAIN_ENDPOINT','task':already}
            if not (HOME/'HUG-engineering.json').is_file() or not HARD.is_file() or not (
                    BOUNDED/'HUG-conditional-dispatch.json').is_file():
                return {'status':'WAITING_SAME_ACTOR_NATIVE_PREREQUISITES'}
            if not (BOUNDED/'HUG-bounded-complete.json').is_file() and (
                    nodes.read(BOUNDED/'HUG-conditional-dispatch.json')['action']=='run_one_complete_436'):
                return {'status':'WAITING_REAL_BOUNDED_B_436'}
            sys.path.insert(0,str(SRC))
            import human_endpoint_hug as actor
            ready = actor.release_condition()
            if not ready['run']:
                result = {'status':'NO_NEW_ENDPOINT_REQUIRED','existing_native_closure':ready,'time':nodes.timestamp()}
                nodes.write(RECEIPT,result)
                return result
            job = min(jobs,key=lambda name:(nodes.read(nodes.ROOT/name/'admission-ready.json')['cloud_running_since'],name))
            choice = {'job':job,'time':nodes.timestamp(),'same_exact_actor':str(HOME/'HUG-fixed-endpoint-authority.json'),
                      'reason':ready,'old_main_endpoint_definition_absent':True,'scope':'one production endpoint B replay only'}
            nodes.write(CHOICE,choice)
        code = [Path(__file__),CHOICE,SRC/'human_endpoint_hug.py',SRC/'human_endpoint_actor.py',
                SRC/'human_closure_expansion.py',HOME/'HUG-fixed-endpoint-authority.json',HOME/'HUG-engineering.json',
                HOME/'policy.json',BOUNDED/'HUG-conditional-dispatch.json']
        publish_task(job,PILOT,SRC/'human_closure_expansion.py',80,345,16,-32,code,arguments=('B',job))
        publish_task(job,REPORT,SRC/'human_endpoint_hug.py',10,40,0,-26,code,after=(PILOT,),arguments=('report',))
        data = {'status':'ENDPOINT_B_SCOPED_CHAIN_QUEUED','job':job,'primary':PILOT,'report':REPORT,
                'time':nodes.timestamp(),'only_one_scoped_full_rollout':True,
                'authorization':str(CHOICE),'source_real_DSW':str(HOME/'HUG-engineering.json')}
        nodes.write(RECEIPT,data)
        return data


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation',choices=('tick',))
    cli.add_argument('jobs',nargs='+',choices=nodes.JOBS)
    print(json.dumps(tick(cli.parse_args().jobs),ensure_ascii=False),flush=True)
