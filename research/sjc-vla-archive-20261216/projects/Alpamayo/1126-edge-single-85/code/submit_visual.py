"""Submit an immutable fixed-seed, single-trajectory development replay for a frozen policy."""
import argparse
import json
import shutil
import subprocess
from checkpoint import TASK, checked, digest, read, save, verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('stage',choices=['dev2048','confirm3072'])
    a=p.parse_args();ver=checked(a.name);verify(a.name)
    assert read(ver/'policy/config.json')['geometry']=='original'
    ref=TASK/'records/round2-cohorts'/a.stage
    rec=TASK/'records'/a.name/a.stage;inputs=rec/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    catalog=read(ref/'MANIFEST.json')
    for file in [*catalog['parts'],'MANIFEST.json']:
        target=inputs/file
        if not target.exists():shutil.copyfile(ref/file,target);target.chmod(0o444)
        assert digest(target)==digest(ref/file)
    score=TASK/'code/score_visual.py'
    assert a.name in ('v010-original-visual','v016-visual-axles') and read(ver/'policy/config.json')['visual_input']=='current standard CAM_F0'
    visual=TASK/'work/f003-vision/development-projected/ACCEPTED.json'
    assert read(visual)['status']=='accepted'
    files=[visual,score,TASK/'code/checkpoint.py',ver/'CHECKPOINT.json',inputs/'MANIFEST.json']
    def submit(jid,argv,deps,n):
        saved=rec/(jid+'.json')
        if saved.exists():assert read(saved)['id']==jid;return
        cmd=[TASK.parents[1]/'compute-pool/bin/pool','submit','--group','edge85-dev2','--id',jid,'--priority','4',
             '--gpus','0','--cpus',str(n),'--mem-gb','48','--require-path','/tmp/alpamayo-edge85-assigned-20261126','--label','mode=production','--env','EDGE85_POLICY='+a.name,
             '--require-status',str(TASK/'records'/a.name/'smoke.json')+'=accepted']
        for f in files:cmd+=['--code',str(f)]
        for d in deps:cmd+=['--after',d]
        q=subprocess.run(cmd+['--','{python}','-B',score,*argv],capture_output=True,text=True)
        if q.returncode:raise RuntimeError(q.stderr+q.stdout)
        save(saved,json.loads(q.stdout))
    prefix=f'edge85-visual-{a.name}-{a.stage}'
    ids=[]
    for i in range(len(catalog['parts'])):
        jid=f'{prefix}-p{i:02}';submit(jid,['score',a.stage,str(i)],[],16);ids.append(jid)
    for v in (1,2):
        submit(f'{prefix}-a{v}',['aggregate',a.stage,'--version',str(v)],ids,8)
if __name__=='__main__':main()
