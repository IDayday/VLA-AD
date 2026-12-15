"""Local dependency controller; scientific compute is submitted through the public pool."""
from b19_common import *
import subprocess,fcntl

def step(branch,name,script,args):
    root=branch_root(branch);folder=root/'resources/controller';folder.mkdir(parents=True,exist_ok=True)
    log=folder/(name+'.log');start=folder/(name+'_STARTED.json');done=folder/(name+'_COMPLETE.json')
    if done.exists():return
    assert not start.exists(),f'Prior incomplete own controller step requires inspection: {start}'
    argv=[sys.executable,'-u','-B',str(ROOT/'code'/script),*map(str,args)]
    save(start,dict(argv=argv,time=stamp(),script=ref(ROOT/'code'/script)))
    print('B19_S2_PREPARATION_STARTED',branch,name,flush=True)
    with log.open('x') as out:
        child=subprocess.Popen(argv,stdout=out,stderr=subprocess.STDOUT)
        while child.poll() is None:
            save(ROOT/'resources/controller/LIVE.json',dict(status='B19_S2_PREPARING_OWN_DEPENDENCY',branch=branch,step=name,
                child_pid=child.pid,pid=os.getpid(),time=stamp()),replace=True);time.sleep(10)
    if child.returncode:
        save(ROOT/'resources/controller/ATTENTION.json',dict(status='OWN_PREPARATION_FAILED',branch=branch,step=name,returncode=child.returncode,log=ref(log),time=stamp()))
        raise RuntimeError((branch,name,child.returncode,str(log)))
    save(done,dict(status='PASS_B19_S2_CONTROLLER_STEP',branch=branch,step=name,log=ref(log),time=stamp()))
    print('B19_S2_PREPARATION_PASS',branch,name,flush=True)

def main():
    folder=ROOT/'resources/controller';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            waiting=[]
            for branch in BRANCHES:
                root=branch_root(branch)
                if not (root/'base/SOURCE_SELECTION_V1.json').exists():waiting.append(branch+':candidate_pool');continue
                if not (root/'base/COMPLETE.json').exists():step(branch,'export','b19_source_prepare_v1.py',['--branch',branch,'--action','export'])
                if not (root/'pairs/CASES.json').exists():step(branch,'failure_cohort','b19_source_prepare_v1.py',['--branch',branch,'--action','cases'])
                if not (root/'acceptance/DSW_ACTOR_PROJECTOR_AND_V2_V1.json').exists():step(branch,'source_DSW','b19_dsw_source_v1.py',['--branch',branch])
                if not (root/'resources/INITIAL_WORKFLOW_TASKS_V1.json').exists():
                    if not (root/'pairs/workers/initial/DSW_PACK4_v1/rank000/COMPLETE.json').exists():
                        step(branch,'initial_GT_DSW_pack4','b19_pairs_v3.py',['worker','--branch',branch,'--phase','initial','--scope','DSW_PACK4_v1','--world',1,'--workers-per-gpu',1])
                    step(branch,'initial_dispatch','b19_initial_dispatch_v4.py',['--branch',branch])
                if not (root/'acceptance/A3_FACTORY_DSW_V1.json').exists():step(branch,'A3_factory_DSW','b19_aux_init_gate_v1.py',['--branch',branch])
                pending=root/'pairs/A64/CASES.json'
                if pending.exists() and not (root/'resources/A64_WORKFLOW_TASKS_V1.json').exists():
                    if read(pending)['scenes'] and not (root/'pairs/workers/A64/DSW_v2/rank000/COMPLETE.json').exists():
                        step(branch,'A64_DSW','b19_pairs_v3.py',['worker','--branch',branch,'--phase','A64','--scope','DSW_v2','--world',1])
                    step(branch,'A64_dispatch','b19_advance_graph_measured_v2.py',['--branch',branch,'--phase','A64'])
                ready=[root/'library/COMPLETE.json',root/'input_cache_post/v1/COMPLETE.json',root/'acceptance/A3_FACTORY_DSW_V1.json']
                if all(p.exists() for p in ready) and not (root/'resources/FEEDBACK_WORKFLOW_TASKS_V1.json').exists():
                    if not (root/'acceptance/FEEDBACK_DSW_V1.json').exists():
                        step(branch,'feedback_DSW','b19_feedback_v1.py',['DSW','--branch',branch])
                        step(branch,'feedback_DSW_accept','b19_feedback_accept_v1.py',['DSW','--branch',branch])
                    step(branch,'feedback_dispatch','b19_advance_graph_measured_v2.py',['--branch',branch,'--phase','feedback'])
                if not (root/'acceptance/FULL_RESULTS_V1.json').exists():waiting.append(branch+':formal_workflow')
            save(folder/'LIVE.json',dict(status='ACTIVE_B19_S2_DEPENDENCY_CONTROLLER',pid=os.getpid(),waiting=waiting,time=stamp()),replace=True)
            if not waiting:
                print('B19_S2_ALL_SEVEN_WORKFLOWS_HAVE_RESULTS',flush=True);return
            time.sleep(60)

if __name__=='__main__':main()
