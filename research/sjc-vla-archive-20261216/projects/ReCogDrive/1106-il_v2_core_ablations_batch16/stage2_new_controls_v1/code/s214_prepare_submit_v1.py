"""DSW raw-vs-reused-context gate, then independent native-score queue workflows."""
from s215_common_v1 import *
import fcntl,subprocess
POOL='/mnt/workspace/compute-pool/bin/pool'

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    while not all(p.exists() for p in [ROOT/'resources/S213_DSW_ACCEPTANCE_V1.json',
            ROOT/'S214_native_random/context/COMPLETE.json',ROOT/'resources/S213_TASK_GRAPH_V1.json']):time.sleep(15)
    paths=read(ROOT/'resources/S213_LIBRARIES_V1.json')['libraries'];checks=[]
    with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for path in paths:
            lib=read(path);log=ROOT/'logs'/f"S214_C{lib['construction_seed']}_DSW.log"
            with log.open('x') as f:
                subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/s214_score_v1.py'),'worker',
                    '--library',path,'--scope','DSW'],stdout=f,stderr=subprocess.STDOUT,check=True)
            receipt=ROOT/'S214_native_random'/f"C{lib['construction_seed']}"/'DSW/rank00/COMPLETE.json'
            check=read(receipt);assert len(check['checks'])==1 and check['checks'][0]['choice_exact']
            checks.append(ref(receipt))
    save(ROOT/'resources/S214_DSW_ACCEPTANCE_V1.json',dict(status='PASS_S214_THREE_RANDOM_BANKS_RAW_NATIVE_DSW',
        rows=checks,one_DSW_card_serial=True,native_raw_visual_context_cache_verified=True))
    tasks=[]
    codes=list((ROOT/'code').glob('s214_*_v1.py'))+[ROOT/'code/s215_common_v1.py',B16/'code/native_nav2_common_v1.py']
    def submit(ident,gpu,cpu,mem,priority,needs,args):
        command=[POOL,'submit','--id',ident,'--group','b16_s214_native_random_v1',
            '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','1800']
        for dep in needs:command+=['--after',dep]
        for p in codes:command+=['--code',str(p)]
        result=json.loads(subprocess.check_output(command+['--','{python}','-u','-B']+list(map(str,args)),text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',result);tasks.append(ident);return ident
    for i,path in enumerate(paths,24):
        prefix=f'b16_s214_n{i:02d}'
        real=submit(prefix+'_real16_v1',16,64,384,-100,[f'b16_s213_n{i:02d}_merge_v1'],
            [ROOT/'code/s214_score_v1.py','launch','--library',path,'--scope','real16'])
        formal=submit(prefix+'_formal_v1',16,64,384,-90,[real],
            [ROOT/'code/s214_score_v1.py','launch','--library',path,'--scope','formal'])
        submit(prefix+'_accept_v1',0,12,96,-110,[formal],[ROOT/'code/s214_accept_v1.py','--library',path])
    save(ROOT/'resources/S214_TASK_GRAPH_V1.json',dict(status='SUBMITTED_THREE_S214_NATIVE_RANDOM_SCORE_WORKFLOWS',
        libraries=paths,tasks=tasks,independent_from_S213_A_and_F_training=True,codes=[ref(p) for p in codes]))
    print('S214_NINE_HIGHEST_PRIORITY_TASKS_SUBMITTED',flush=True)
    subprocess.run([POOL,'watch','--group','b16_s214_native_random_v1'],check=True)

if __name__=='__main__':main()
