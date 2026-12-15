"""Use the same frozen generation/scoring functions for the two additional optical ablations."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
from pathlib import Path
import native_benchmark as core
from native_optics_branches import EXTRA
from native_cohorts import REC
from checkpoint import TASK,read,save,checked,digest,verify
from final_round2 import submit

def score(name,stage,part):
    # Fresh official evaluator process per protocol and rank, as in the original campaign.
    _,root,manifest=core.paths(name,stage,part);receipt=read(root/'INFERRED.json')
    assert receipt['observations']==len(read(manifest))
    cpus=sorted(os.sched_getaffinity(0));ranks=min(8,len(cpus))
    for v in (1,2):
        def run(i):
            cache=root/f'cache-{v}-{i}';cache.mkdir(exist_ok=True)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(cache/'mpl'),NUMBA_CACHE_DIR=str(cache/'numba'))
            with (root/f'score-{v}-{i}.log').open('a') as log:
                subprocess.run(['taskset','-c',','.join(map(str,cpus[i::ranks])),sys.executable,'-B',__file__,'worker',name,stage,str(part),str(v),str(i),str(ranks)],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(ranks) as ex:list(ex.map(run,range(ranks)))
    save(root/'SCORED.json',dict(status='accepted',archive=receipt['archive'],ranks=ranks,observations=receipt['observations']))
def queue(name,stage):
    assert name in EXTRA and stage in ('native384','nativefull')
    verify(name)
    if stage=='nativefull':assert read(REC/'FREEZE.json')['winner']==name
    p=checked(name);folder=TASK/'records'/name/stage;folder.mkdir(parents=True,exist_ok=True)
    m=REC/'cohorts'/stage;cat=read(m/'MANIFEST.json')
    entry=Path(__file__).resolve();files=[entry,TASK/'code/native_benchmark.py',TASK/'code/native_cohorts.py',TASK/'code/native_optics_branches.py',TASK/'code/checkpoint.py',p/'CHECKPOINT.json',m/'MANIFEST.json',REC/'SELECTION-2.json']
    ids=[];prefix=f'edge85-stock-{name}-{stage}'
    for i in range(len(cat['parts'])):
        tag=f'{i:02}';infer_id=f'{prefix}-i{tag}';score_id=f'{prefix}-s{tag}';ids.append(score_id)
        src=[*files,m/f'part-{tag}.json',m/f'loc-{tag}.json']
        submit(infer_id,'edge85-stock',folder,[entry,'infer',name,stage,str(i)],src,16,112,512,8 if stage=='native384' else 10,statuses=[TASK/'records'/name/'smoke.json'])
        submit(score_id,'edge85-stock',folder,[entry,'score',name,stage,str(i)],src,0,16,48,4,after=[infer_id])
    sums=[]
    for v in (1,2):
        sid=f'{prefix}-a{v}';sums.append(sid);submit(sid,'edge85-stock',folder,[entry,'aggregate',name,stage,str(v)],files,0,8,48,4,after=ids)
    submit(prefix+'-check','edge85-stock',folder,[entry,'accept',name,stage],files,0,2,4,4,after=sums)
if __name__=='__main__':
    op,name,stage,*rest=sys.argv[1:];assert name in EXTRA
    core.NAMES=(*core.NAMES,*EXTRA)
    {'queue':queue,'score':score,'infer':core.infer,'worker':core.worker,'aggregate':core.aggregate,'accept':core.accept}[op](name,stage,*map(int,rest))
