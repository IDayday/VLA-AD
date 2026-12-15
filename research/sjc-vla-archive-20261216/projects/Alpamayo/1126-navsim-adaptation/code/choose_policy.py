"""Freeze one policy per model from development scores before NAVTEST inference."""
import json
import sys
from pathlib import Path
from cohorts import TASK

def choose(model):
    work=TASK/'work'
    specs=[('standard',v) for v in (['history','three','history-three','wide'] if model=='1.5' else ['jitter','wide'])]
    specs+=[('interpolation','flow')]
    if model=='1.5':
        specs.append(('navigation','cfg'))
    means=[]
    for phase,variant in specs:
        root=work if phase=='standard' else work/phase
        accepted=json.loads((root/'dev'/model/'ACCEPTED.json').read_text())
        assert accepted['status']=='accepted'
        ds=[]
        for version in (1,2):
            score=json.loads((root/'dev'/model/f'{variant}-v{version}.json').read_text())
            assert score['endpoints']==32 and score['seeds']==[20261121]
            ds.append(score['delta'])
        means.append(dict(phase=phase,variant=variant,delta=ds,mean=sum(ds)/2))
    choice=max(means,key=lambda r:r['mean'])
    output=work/f'choice-{model}.json'
    record=dict(model=model,development=means,selected=choice)
    if output.exists() and json.loads(output.read_text())!=record:
        raise ValueError('Frozen selection differs')
    output.write_text(json.dumps(record,indent=1))
    return choice

if __name__=='__main__':
    import subprocess
    model=sys.argv[1]
    winning=choose(model)
    if winning['phase']=='standard':
        params=['submit.py','holdout',model,winning['variant']]
    else:
        params=['submit_probe.py',winning['phase'],'holdout',model]
    subprocess.run([sys.executable,'-B',TASK/'code'/params[0],*params[1:]],check=True)
