"""A queued CPU measurement starts only after the node's fill task has drained."""
from b21_common_v1 import *
import subprocess,socket,argparse

def main(argv):
    assert os.getenv('COMPUTE_POOL_RUN_DIR') and os.getenv('COMPUTE_POOL_TASK','').startswith('b21_')
    if argv and argv[0]=='--':argv=argv[1:]
    assert argv
    node=socket.gethostname();task=os.environ['COMPUTE_POOL_TASK'];begin=time.perf_counter()
    folder=ROOT/'resources/no_fill_measurements_v1'/node;folder.mkdir(parents=True,exist_ok=True)
    marker=folder/(task+'.json');assert not marker.exists()
    def state(phase):
        save(marker,dict(status='ACTIVE' if phase!='COMPLETE' else 'INACTIVE',phase=phase,node=node,task=task,
            pid=os.getpid(),time=stamp(),updated_epoch=time.time()),replace=True)
    state('WAITING_FILL_QUIESCENCE')
    aux=W/'1110-posttrained_base_repair_workflow_batch19/stage2/auxiliary_gpu_fill_v1'
    while True:
        live=read(POOL/'nodes'/node/'LIVE.json');control=read(aux/'CONTROL.json')
        fills=[v['id'] for v in live.get('tasks',[]) if v['id'].startswith('idlefill_')]
        fresh=time.time()-control.get('updated_epoch',0)<90
        if not fills and fresh and not control.get('allowed_nodes',{}).get(node,False):break
        state('WAITING_FILL_QUIESCENCE');time.sleep(2)
    measured=time.perf_counter();state('MEASURING_WITHOUT_FILL')
    child=subprocess.Popen(argv)
    while True:
        try:
            rc=child.wait(timeout=15);break
        except subprocess.TimeoutExpired:
            state('MEASURING_WITHOUT_FILL')
    end=time.perf_counter();state('COMPLETE')
    save(folder/(task+'_COST.json'),dict(status='COMPLETE_B21_CPU_MEASUREMENT_WITHOUT_FILL',time=stamp(),
        node=node,task=task,command=argv,returncode=rc,
        fill_quiescence_wait_seconds=measured-begin,measured_child_wall_seconds=end-measured,
        full_task_wall_seconds=end-begin,CPU_stage_may_overlap_real_science_but_never_fill=True,
        guard_marker=str(marker),quiescence_wait_not_method_compute=True))
    raise SystemExit(rc)

if __name__=='__main__':main(sys.argv[1:])
