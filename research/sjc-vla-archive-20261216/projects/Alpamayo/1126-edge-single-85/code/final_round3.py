"""Launch at most one further full evaluation, using only predeclared training-side comparisons to rank it."""
from pathlib import Path
import hashlib
import sys
from checkpoint import TASK,read,save,digest,checked,verify,now
from final_round2 import RECORD,ANCHOR,SEEDS,submit,prepare_inputs
RULE=RECORD/'round3-cohorts/SELECTION.json'

def rank(name):
    data=[]
    for stage in ('dev2048','confirm3072'):
        rd=RECORD/name/stage
        f=next((p for p in [rd/'VS_V008.json',rd/'PARENT_COMPARISON.json'] if p.is_file() and read(p)['parent']==ANCHOR),None)
        if f is None:return None
        m=read(f);assert m['version']==name and m['stage']==stage
        data.append((digest(f),[m['results'][str(v)]['delta'] for v in (1,2)]))
    gains=data[0][1]+data[1][1]
    return dict(key=[min(gains),sum(gains)/4],gains=gains,files=[x[0] for x in data])

def choose(previous):
    rule=read(RULE)
    result=read(RECORD/previous/'fulltest/ACCEPTED.json')
    assert result['status']=='accepted'
    if result['both_above_85']:return None
    candidate={}
    for n in rule['candidates']:
        assert (RECORD/n/'selection.json').is_file()
        candidate[n]=rank(n)
    prior=rank(previous);options=[(v['key'],n) for n,v in candidate.items() if v and v['key'][0]>0 and v['key']>prior['key']]
    if not options:return None
    _,name=max(options);verify(name)
    rec=RECORD/name/'fulltest';rec.mkdir(exist_ok=True);f=rec/'FREEZE.json'
    body=dict(version=name,archive=digest(checked(name)/'CHECKPOINT.json'),seeds=SEEDS,rule=digest(RULE),development=candidate,
              preceding_policy=previous,preceding_development=prior,scope='Full NAVTEST single trajectory per fixed seed, official v1.1 and v2.2.')
    if not f.exists():
        assert not list(rec.glob('v?-paired.csv'))
        save(f,dict(body,utc=now()));f.chmod(0o444)
    else:assert all(read(f)[k]==v for k,v in body.items())
    return name,rec

def visuals(name,rec,m,side):
    rows=[{k:c[k] for k in ('token','frame_index','raw_path','sensor_root')} for part in m['parts'] for c in read(rec/'inputs'/part)]
    rows.sort(key=lambda c:(c['raw_path'],c['frame_index']));assert len(rows)==12146
    path=rec/'visual-inputs.json'
    if path.exists():assert read(path)==rows
    else:save(path,rows);path.chmod(0o444)
    front_index=TASK/'work/f003-vision/test-projected/ACCEPTED.json'
    for stream,fit,cache,feature,index in [('front','f003-vision','f003-vision','front_features.py','visual_index.py')]+([('side','f007-three-views','f007-sides','side_features.py','side_index.py')] if side else []):
        run=TASK/'work'/cache;raw=run/'test/ACCEPTED.json';idx=run/'test-projected/ACCEPTED.json';d=TASK/'fits'/fit
        if raw.exists():
            rr=read(raw);assert rr['status']=='accepted' and rr['manifest']==digest(path) and rr['source']==digest(d/feature) and rr['rows']==12146
        else:
            code=TASK/'code/followup_extract.py'
            submit(f'edge85-r3-{name}-{stream}-extract','edge85-final',rec,[code,name,stream],[code,path,rec/'FREEZE.json',d/'run.sh',d/'extract.py',d/feature],
                   16,112,384,5,statuses=[RECORD/name/'smoke.json'])
        if idx.exists():
            assert read(idx)['rows']==12146
        else:
            code=TASK/'code'/index
            gates=[raw] if stream=='front' else [raw,front_index]
            submit(f'edge85-r3-{name}-{stream}-index','edge85-final',rec,[code,'test'],[code,path,rec/'FREEZE.json'],
                   0,4,8,4,dict(OPENBLAS_NUM_THREADS='4'),gates)
    return TASK/'work'/('f007-sides' if side else 'f003-vision')/'test-projected/ACCEPTED.json'

def wide_lookup(rec,m):
    base=TASK.parent/'1126-navsim-adaptation/work/full';mapping={};refs={}
    for path in sorted(base.glob('part-*/cases.json')):
        receipt=read(path.parent/'INFERRED.json');assert receipt['status'] in ('accepted','inferred') and receipt['variant']=='wide'
        refs[path.parent.name]=dict(cases=digest(path),inference=digest(path.parent/'INFERRED.json'))
        for i,c in enumerate(read(path)):
            token=c['token'];assert token not in mapping
            mapping[token]=str(path.parent/'predictions'/f'rank-{i%16:02}'/(token+'.json'))
    assert set(mapping)=={c['token'] for part in m['parts'] for c in read(rec/'inputs'/part)}
    f=rec/'wide-lookup.json';v=dict(sources=refs,predictions=mapping)
    if f.exists():assert read(f)==v
    else:save(f,v);f.chmod(0o444)
    return f

def launch(name,rec):
    m=prepare_inputs(rec);status=[RECORD/name/'smoke.json'];code=TASK/'code/score_round2.py';extra=[]
    if name in ('v015-three-views','v016-visual-axles'):
        side=name=='v015-three-views';status.append(visuals(name,rec,m,side));code=TASK/'code'/('score_side.py' if side else 'score_visual.py')
    elif name=='v014-wide-large':
        extra.append(wide_lookup(rec,m));code=TASK/'code/full_wide_score.py'
    sources=[code,rec/'FREEZE.json',rec/'inputs/MANIFEST.json',checked(name)/'CHECKPOINT.json',TASK/'code/checkpoint.py',*extra];jobs=[];env=dict(EDGE85_POLICY=name)
    prefix=f'edge85-r3-{name}-full'
    for i in range(len(m['parts'])):
        jid=f'{prefix}-p{i:02}';submit(jid,'edge85-final',rec,[code,'score','fulltest',str(i)],sources,0,16,48,4,env,status);jobs.append(jid)
    for v in (1,2):submit(f'{prefix}-a{v}','edge85-final',rec,[code,'aggregate','fulltest','--version',str(v)],sources,0,8,48,4,env,status,jobs)
    full=[dict(c,score_part=Path(part).stem) for part in m['parts'] for c in read(rec/'inputs'/part)];direct=[];logs=set()
    for c in sorted(full,key=lambda c:hashlib.sha256(('edge85-final-parity/'+c['token']).encode()).digest()):
        if c['log_name'] in logs:continue
        logs.add(c['log_name']);direct.append(c)
        if len(direct)==32:break
    dpath=rec/'direct32.json'
    if dpath.exists():assert read(dpath)==direct
    else:save(dpath,direct);dpath.chmod(0o444)
    driver=TASK/'code/final_direct.py'
    submit(f'{prefix}-direct16','edge85-final',rec,[driver,name],[driver,dpath,rec/'FREEZE.json',checked(name)/'CHECKPOINT.json'],16,112,512,5,env,
            [rec/'v1.json',rec/'v2.json'],[f'{prefix}-a1',f'{prefix}-a2'])
if __name__=='__main__':
    found=choose(sys.argv[1])
    if found:launch(*found);print(found[0])
