"""Bind a single round-two test to session-disjoint development selection and a verified policy archive."""
import hashlib
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import subprocess
from checkpoint import TASK,checked,digest,read,save,verify

RECORD=TASK/'records'
ROUND=RECORD/'round2-cohorts/SELECTION.json'
ANCHOR='v008-original-residual'
SEEDS=[20261121,20261122,20261123]

def select():
    rule=read(ROUND);ranking=[];audit={}
    for version in rule['candidates']:
        folder=RECORD/version
        decision=read(folder/'selection.json')
        arms=[];sources={}
        for stage in rule['cohorts']:
            key='PARENT_COMPARISON.json' if version=='v009-original-large' else 'VS_V008.json'
            f=folder/stage/key
            if not f.exists():continue
            res=read(f)
            assert res['version']==version and res['parent']==ANCHOR and res['stage']==stage
            sources[stage]=digest(f)
            arms.extend(float(res['results'][v]['delta']) for v in ('1','2'))
        audit[version]=dict(state=decision['status'],evaluations=sources,paired=arms)
        if len(arms)==4 and min(arms)>0:ranking.append((min(arms),sum(arms)/4,version))
    if not ranking:raise ValueError('No uniformly improved policy; continue training-side research.')
    ranking.sort(reverse=True)
    name=ranking[0][-1];verify(name)
    chosen=RECORD/name/'fulltest';chosen.mkdir(exist_ok=True)
    freeze=chosen/'FREEZE.json'
    cert=dict(version=name,archive=digest(checked(name)/'CHECKPOINT.json'),rule=digest(ROUND),development=audit,
              evaluation='Full standard NAVTEST, 12146 unique endpoint tokens, three fixed seeds, one original Edge trajectory per seed and frozen calibrators. Official v1.1 and v2.2 single-stage.',seeds=SEEDS)
    if freeze.exists():
        previous=read(freeze);assert all(previous[k]==v for k,v in cert.items())
    else:
        assert not list(chosen.glob('v?-paired.csv'))
        save(freeze,dict(cert,utc=datetime.now(timezone.utc).isoformat()));freeze.chmod(0o444)
    return name,chosen

def submit(jid,group,folder,argv,sources,gpus,cpus,mem,priority,env=None,statuses=(),after=()):
    receipt=folder/(jid+'.json')
    if receipt.exists():assert read(receipt)['id']==jid;return
    cmd=[TASK.parents[1]/'compute-pool/bin/pool','submit','--id',jid,'--group',group,'--priority',str(priority),
         '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--require-path','/tmp/alpamayo-edge85-assigned-20261126','--label','mode=production']
    for k,v in (env or {}).items():cmd+=['--env',k+'='+v]
    for f in statuses:cmd+=['--require-status',str(f)+'=accepted']
    for job in after:cmd+=['--after',job]
    for f in sources:cmd+=['--code',str(f)]
    q=subprocess.run(cmd+['--','{python}','-B',*argv],text=True,capture_output=True)
    if q.returncode:raise RuntimeError(q.stderr+q.stdout)
    save(receipt,json.loads(q.stdout))

def prepare_inputs(chosen):
    src=RECORD/ANCHOR/'fulltest/inputs';dest=chosen/'inputs';dest.mkdir(exist_ok=True)
    manifest=read(src/'MANIFEST.json')
    assert manifest['endpoints']==manifest['observations']==12146 and manifest['sessions']==44 and manifest['split']=='TEST'
    for fname in ['MANIFEST.json',*manifest['parts']]:
        target=dest/fname
        if not target.exists():shutil.copyfile(src/fname,target);target.chmod(0o444)
        assert digest(target)==digest(src/fname)
    return manifest

def prepare_visual(chosen,name,manifest):
    visual=[{k:r[k] for k in ('token','frame_index','raw_path','sensor_root')} for fn in manifest['parts'] for r in read(chosen/'inputs'/fn)]
    assert len(visual)==len({r['token'] for r in visual})==12146
    visual.sort(key=lambda r:(r['raw_path'],r['frame_index']))
    f=chosen/'visual-inputs.json'
    if f.exists():assert read(f)==visual
    else:save(f,visual);f.chmod(0o444)
    env=dict(EDGE85_POLICY=name)
    code=TASK/'code/extract_visual_test.py';fit=TASK/'fits/f003-vision';sources=[code,f,chosen/'FREEZE.json',fit/'front_features.py',fit/'extract.py',fit/'run.sh']
    area=TASK/'work/f003-vision'
    submit('edge85-rd2-visual-test-extract','edge85-final',chosen,[code],sources,16,112,384,5,env,[RECORD/name/'smoke.json'])
    idx=TASK/'code/visual_index.py'
    submit('edge85-rd2-visual-test-index','edge85-final',chosen,[idx,'test'],[idx,fit/'visual_head.py',chosen/'FREEZE.json'],0,4,8,4,
          dict(OPENBLAS_NUM_THREADS='4'),[area/'test/ACCEPTED.json'],['edge85-rd2-visual-test-extract'])
    return area/'test-projected/ACCEPTED.json'

def main():
    name,chosen=select();m=prepare_inputs(chosen);env={'EDGE85_POLICY':name}
    status=[RECORD/name/'smoke.json'];visual=name=='v010-original-visual'
    if visual:status.append(prepare_visual(chosen,name,m))
    code=TASK/'code'/('score_visual.py' if visual else 'score_round2.py')
    sources=[code,checked(name)/'CHECKPOINT.json',chosen/'FREEZE.json',chosen/'inputs/MANIFEST.json',TASK/'code/checkpoint.py']
    prefix=f'edge85-rd2-{name}-fulltest';jobs=[]
    for i in range(len(m['parts'])):
        jid=f'{prefix}-p{i:02}';submit(jid,'edge85-final',chosen,[code,'score','fulltest',str(i)],sources,0,16,48,4,env,status);jobs.append(jid)
    for v in (1,2):submit(f'{prefix}-a{v}','edge85-final',chosen,[code,'aggregate','fulltest','--version',str(v)],sources,0,8,48,4,env,status,jobs)
    cases=[dict(c,score_part=Path(part).stem) for part in m['parts'] for c in read(chosen/'inputs'/part)]
    direct=[];logs=set()
    for c in sorted(cases,key=lambda c:hashlib.sha256(('edge85-final-parity/'+c['token']).encode()).digest()):
        if c['log_name'] in logs:continue
        logs.add(c['log_name']);direct.append(c)
        if len(direct)==32:break
    assert len(direct)==32
    dpath=chosen/'direct32.json'
    if not dpath.exists():save(dpath,direct);dpath.chmod(0o444)
    else:assert read(dpath)==direct
    driver=TASK/'code/final_direct.py'
    submit(f'{prefix}-direct16','edge85-final',chosen,[driver,name],[driver,dpath,chosen/'FREEZE.json',checked(name)/'CHECKPOINT.json'],
           16,112,512,5,env,[chosen/'v1.json',chosen/'v2.json'],[f'{prefix}-a1',f'{prefix}-a2'])
    print(name,'fulltest bound',flush=True)
if __name__=='__main__':main()
