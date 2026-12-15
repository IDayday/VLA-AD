"""Submit two continuations of the existing budget and two complete validation cohorts."""
import subprocess,datetime
from common import *

def main():
    deploy=ROOT/'dlc-run';root=deploy/'resume-20261213'
    schedule=read(deploy/'schedule.json');plan=read(root/'batch/active-plan.json')
    if read(root/'reuse-validation.json')['status']!='PASS':raise ValueError('Partial-camera reuse not verified')
    if read(root/'checkpoint.json')['status']!='PAUSED_AND_VERIFIED':raise ValueError('Checkpoint not verified')
    pool=Path('/mnt/workspace/compute-pool/pools/main')
    def submit(ident,argv):
        receipt=root/'submissions'/(ident+'.json')
        if receipt.exists():return read(receipt)
        if (pool/'tasks'/(ident+'.json')).exists():raise ValueError('Submission exists without local receipt; inspect '+ident)
        job=subprocess.run(argv,cwd=TASK,text=True,capture_output=True)
        if job.returncode:raise RuntimeError(job.stdout[-500:]+job.stderr[-1500:])
        spec=read(pool/'tasks'/(ident+'.json'))
        if spec['priority']!=101 or spec['group']!=schedule['group']:raise ValueError('Wrong queue order')
        result=dict(id=ident,submitted=True,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            stdout=job.stdout,priority=spec['priority'],resources=spec['resources'],code_files=spec['code_files'])
        save_json(receipt,result)
        print('SUBMITTED',ident,spec['resources'],flush=True)
        return result
    gpu=[submit(n['id'],n['pool_argv']) for n in plan['nodes']]
    save_json(root/'batch/submitted.json',dict(group=schedule['group'],submitted=True,ids=[x['id'] for x in gpu]))
    schedule.update(submitted=True,ids=[x['id'] for x in gpu])
    for path in [root/'schedule.json',deploy/'schedule.json']:save_json(path,schedule)
    qa=[]
    for i in range(2):
        ident=f'wm2-p3-resume-quality-{i:02d}-20261213'
        argv=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',schedule['group'],
            '--gpus','0','--cpus','16','--mem-gb','128','--priority',str(schedule['priority']),
            '--label','mode=production','--stall-seconds','7200','--timeout-seconds','86400',
            '--cwd',str(TASK),'--require-path','/usr/local/PPU_SDK/envsetup.sh',
            '--require-path',str(TASK.parent.parent/'Alpamayo/1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python')]
        for x in gpu:argv+=['--after',x['id']]
        for file in ['run.sh','batch_edits.py','build_training.py','verify_index.py',
                     'phase3/common.py','phase3/shard_qa_resume.py','phase3/semantic_check.py']:
            argv+=['--code',str(TASK/'code'/file)]
        argv+=['--','bash','code/run.sh','phase3/shard_qa_resume',str(i),'--workers','8']
        qa.append(submit(ident,argv))
    save_json(root/'quality-tasks.json',dict(group=schedule['group'],ids=[r['id'] for r in qa],
        cohort_sizes=[read(Path(p))['episodes'] for p in read(root/'quality-plans.json')],
        scope='Both full cohorts include accepted smoke, sealed completed cases, and both continuation shards'))
    print('CONTINUATION_QUEUED',schedule['formal'],schedule['missing_cameras'],'priority',schedule['priority'],flush=True)
if __name__=='__main__':main()
