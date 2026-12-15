"""Check actual first feedback outputs on every newly admitted node after five minutes."""
from admit_temporary_extra_four_20261108_v1 import *
import numpy as np
def main():
    nodes=read(OUT/'FOUR_EXTRA_ADMISSION_ACCEPTANCE_V1.json')['nodes'];completed=set()
    cases=read(read(ROOT/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases']
    folder=OUT/'first_work_reviews';folder.mkdir(parents=True,exist_ok=True)
    while len(completed)<4:
        for job,entry in nodes.items():
            if job in completed:continue
            live=read(QUEUE/'nodes'/entry['node']/'LIVE.json');tasks=[t for t in live.get('tasks',[]) if len(t['allocation']['devices'])==16]
            if not tasks:continue
            task=tasks[0]['id'];started=read(QUEUE/'claims'/task/'STARTED.json');elapsed=time.time()-datetime.datetime.fromisoformat(started['time']).timestamp()
            if elapsed<300:continue
            definition=read(QUEUE/'tasks'/(task+'.json'));argv=definition.get('argv',definition.get('command',[]))
            if not isinstance(argv,list):raise RuntimeError('Inspect non-list first task argv before accepting')
            argv=[str(v).replace('{workspace}','/mnt/workspace').replace('{python}',sys.executable) for v in argv]
            if not any(str(x).endswith('feedback_job.py') for x in argv):
                print('NEW_TEMPORARY_NODE_FIRST_TASK_NEEDS_OWN_SCIENCE_REVIEW',job,task,flush=True);completed.add(job);continue
            library=Path(argv[argv.index('--library')+1]);lib=read(library);pool=int(argv[argv.index('--pool')+1]);world=int(argv[argv.index('--world')+1])
            root=ROOT/'feedback'/lib['branch']/lib['variant']/f'K{lib["K"]}/formal/cases';unit=np.load(lib['artifact']['path'])['delta'];checks=[]
            for rank in range(pool*64,pool*64+16):
                for offset in range(2):
                    index=rank+offset*world
                    if index>=len(cases):continue
                    p=root/cases[index]['token']/'COMPLETE.json'
                    if not p.exists():continue
                    d=read(p)
                    if datetime.datetime.fromisoformat(d['time']).timestamp()<datetime.datetime.fromisoformat(started['time']).timestamp():continue
                    assert d['index']==index and d['library']==ref(library) and d['K']==lib['K']
                    assert ref(d['arrays']['path'])==d['arrays'];z=np.load(d['arrays']['path'])
                    assert z['trajectories'].shape==(1,lib['K']+1,5,8,3) and np.isfinite(z['trajectories']).all()
                    assert z['states'].dtype==np.float64 and np.isfinite(z['states']).all()
                    assert np.array_equal(z['delta'][0],unit)
                    assert abs(z['conditional_own'][0,0]-cases[index]['base_own']).max()<1e-8
                    assert z['components'].min()>=0 and z['components'].max()<=1
                    checks.append(dict(index=index,source=ref(p),actual_G5_all_candidates_and_noises=True,Base_exact=True,float64_states=True))
                    if len(checks)>=3:break
                if len(checks)>=3:break
            if len(checks)<3:
                assert elapsed<900,(job,task,'Insufficient committed scientific feedback after fifteen minutes');continue
            result=dict(status='PASS_NEW_TEMPORARY_NODE_FIRST_ACTUAL_FEEDBACK_CONTENT',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                job=job,node=entry['node'],task=task,elapsed_since_first_task_start=elapsed,checks=checks,
                preflight=entry['preflight'],not_full_population_acceptance=True,no_task_or_queue_change=True)
            save(folder/(job+'.json'),result);completed.add(job)
            print('TEMPORARY_NODE_FIVE_MINUTE_ACTUAL_CONTENT_PASS',job,task,round(elapsed,1),flush=True)
        if len(completed)<4:time.sleep(60)
    save(OUT/'FIRST_WORK_REVIEW_ACCEPTANCE_V1.json',dict(status='COMPLETE_FOUR_TEMPORARY_NODE_INITIAL_WORK_REVIEWS',jobs=sorted(completed)))
    print('ALL_FOUR_TEMPORARY_FIRST_TASKS_REVIEWED',flush=True)
if __name__=='__main__':main()
