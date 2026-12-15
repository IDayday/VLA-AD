"""Seal a finished time window, then release only the authorized nodes or keep the third."""
import argparse,subprocess,sys,time,datetime
from common import *
sys.path.insert(0,'/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code')
from cloud_api import request
from cloud_release import release
from poollib.common import read as public_read
DEST=ROOT/'dlc-run/window-20261214';POOL=Path('/mnt/workspace/compute-pool/pools/main')
def main():
    p=argparse.ArgumentParser();p.add_argument('index',type=int);a=p.parse_args()
    node=read(DEST/'plan.json')['nodes'][a.index];run=Path(node['run']);target=node['target_job']
    handled=DEST/'handled'/(node['id']+'.json')
    if handled.exists():print('ALREADY_HANDLED',node['id']);return
    state=read(run/'window.json');deadline=datetime.datetime.fromisoformat(state['deadline']).timestamp()
    if state['status']=='RUNNING' and time.time()<deadline:raise ValueError('Rendering window is still active')
    argv=['/mnt/workspace/bin/dlc-connect','exec',target,'-o','json','--exec-limits','relaxed','--timeout','3m','--',
        'python3','-B',str(TASK/'code/phase3/confirm_window_stop.py'),node['id'],str(run)]
    if time.time()>=deadline:argv+=['--force-deadline']
    result=subprocess.run(argv,cwd=TASK,text=True,capture_output=True)
    if result.returncode:raise RuntimeError(result.stderr[-1000:])
    bridge=__import__('json').loads(result.stdout);save_json(DEST/'disposition'/(node['id']+'-bridge.json'),bridge)
    if bridge.get('Code')!='Success' or bridge.get('RemoteExitCode')!=0 or bridge.get('ExecutionState')!='completed':
        raise ValueError('Stop confirmation was not completed; inspect independent node state')
    if bridge['Target']['JobId']!=target:raise ValueError('Bridge reached another node')
    if not (DEST/'checkpoints'/f'node-{a.index:03d}/checkpoint.json').exists():
        subprocess.run(['bash','code/run.sh','phase3/window_checkpoint',str(a.index)],cwd=TASK,check=True)
    checkpoint=read(DEST/'checkpoints'/f'node-{a.index:03d}/checkpoint.json')
    end=time.monotonic()+120
    while True:
        live=public_read(POOL/'nodes'/(target+'-master-0')/'LIVE.json')
        if not live.get('tasks') and not live.get('unresolved'):break
        if time.monotonic()>end:raise TimeoutError('Public worker still has a task reservation')
        time.sleep(5)
    if node['release_after']:
        disposition=release(target,DEST/'releases'/target)
    else:
        if target!='dlch51tsb9i3j45f':raise ValueError('Unexpected keep-node assignment')
        subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','accept',target+'-master-0'],check=True,stdout=subprocess.DEVNULL)
        cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+target)
        if cloud['Status']!='Running':raise ValueError('Kept node is not running')
        disposition=dict(job=target,status=cloud['Status'],released=False,public_accepting=True)
        save_json(DEST/'kept-node.json',disposition)
    save_json(handled,dict(task=node['id'],time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        checkpoint=checkpoint,disposition=disposition))
    print('WINDOW_SAVED_AND_DISPOSED',node['id'],checkpoint['new_cameras'],disposition,flush=True)
if __name__=='__main__':main()
