"""Submit one resident full-test run per frozen policy, followed by per-protocol aggregation."""
from checkpoint import TASK,checked
from persistent_full import BASE,FINAL
from persistent_launch import EXEC
from final_round2 import submit


def main():
    cpu_env=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for name in (BASE,FINAL):
        dest=TASK/'records'/name/'persistent-full'
        dest.mkdir(parents=True,exist_ok=True)
        entry=TASK/'code/persistent_full.py'
        sources=[TASK/'code'/f for f in ('persistent_full.py','persistent_infer.py','persistent_launch.py','persistent_bench.py',
                                         'persistent_score.py','native_outcomes.py')]
        sources.extend([checked(name)/'CHECKPOINT.json',EXEC/'full-score-locators.json',EXEC/'full-observation-locators.json',
                       EXEC.parent/'EXECUTION-CHANGE.json',EXEC.parent/'FREEZE.json',EXEC/'PIPELINE-VALIDATED.json'])
        revision='v3' if name==FINAL else 'v2'
        prefix=f'edge85-persistent-{name}-full-{revision}'
        compute=prefix+'-compute'
        submit(compute,'edge85-stream',dest,[entry,'run',name],sources,16,160,1250,1 if name==FINAL else 3,
               cpu_env,statuses=[EXEC/'PERFORMANCE.json',EXEC/'PIPELINE-VALIDATED.json'])
        scoring=TASK/'code/persistent_missing_scores.py' if name==FINAL else entry
        score_inputs=[scoring,EXEC/'full-score-locators.json',checked(name)/'CHECKPOINT.json']
        reducers=[]
        for version in (1,2):
            job=prefix+f'-a{version}';reducers.append(job)
            argv=[scoring,str(version)] if name==FINAL else [entry,'aggregate',name,str(version)]
            submit(job,'edge85-stream',dest,argv,score_inputs,0,8,64,2,cpu_env,after=[compute])
        argv=[scoring,'accept'] if name==FINAL else [entry,'accept',name]
        submit(prefix+'-check','edge85-stream',dest,argv,score_inputs,0,2,4,2,cpu_env,after=reducers)


if __name__=='__main__':main()
