"""DSW CPU-only integration: a synthetic existing fill must drain before measured child starts."""
from b21_common_v1 import *
import socket,threading

def main():
    import b21_no_fill_cpu_job_v1 as fence
    root=ROOT/'engineering/no_fill_cpu_fence_DSW_v1';root.mkdir(parents=True,exist_ok=False)
    fake=root/'isolated_pool';node=socket.gethostname();live=fake/'nodes'/node/'LIVE.json'
    live.parent.mkdir(parents=True);live.write_text(json.dumps(dict(tasks=[dict(id='idlefill_ENGINEERING_NOT_A_REAL_JOB')])))
    fence.POOL=fake;os.environ['COMPUTE_POOL_RUN_DIR']=str(root);os.environ['COMPUTE_POOL_TASK']='b21_fence_DSW_v1'
    marker=ROOT/'resources/no_fill_measurements_v1'/node/'b21_fence_DSW_v1.json';child=root/'MEASURED_CHILD.json'
    def drain():
        while not marker.exists():time.sleep(.02)
        time.sleep(.5);assert not child.exists()
        live.write_text(json.dumps(dict(tasks=[])))
    t=threading.Thread(target=drain);t.start()
    code="import json,pathlib,time;pathlib.Path("+repr(str(child))+").write_text(json.dumps({'time':time.time(),'engineering_only':True}))"
    try:fence.main([sys.executable,'-B','-c',code])
    except SystemExit as e:assert e.code==0,e.code
    t.join();assert child.exists() and read(marker)['status']=='INACTIVE'
    receipt=read(marker.with_name('b21_fence_DSW_v1_COST.json'));assert receipt['fill_quiescence_wait_seconds']>=.5
    save(root/'COMPLETE.json',dict(status='PASS_B21_DSW_CPU_COST_FENCE_DRAINS_FILL_BEFORE_CHILD',time=stamp(),receipt=receipt,
        no_GPU_process_started=True,no_public_task_worker_control_or_node_changed=True))
    print('B21_NO_FILL_CPU_FENCE_DSW_PASS',receipt['fill_quiescence_wait_seconds'],flush=True)

if __name__=='__main__':main()
