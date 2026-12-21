"""Copy only aggregate results. Check training provenance and hashes against the old receipts."""
import hashlib,json,sys
from pathlib import Path
out,target=map(Path,sys.argv[1:3])
prior=Path(sys.argv[3])
def read(f):
    return json.loads(f.read_bytes())
def emit(name,value):
    dest=target/(name+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(value,allow_nan=False,indent=1)+'\n')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
pilot=read(out/'inner-pilot.json')
allarms=['direct','utility','both','blind']
proceed=any(pilot['paired'][a+'_minus_base']['S'][0]>0 or
            pilot['levels'][a]['joint_oracle'][0]-pilot['levels']['flat']['joint_oracle'][0]>=.5
            for a in allarms)
for name in ['union','components','ep-split','inner-pilot']:
    emit(name,read(out/(name+'.json')))
inner=pilot
if proceed:
    inner=read(out/'inner-full.json')
    emit('inner-full',inner)
info=dict(code='ee333046be76969b71c515e65ab50a95c36616c8',
          training_frames=16384,inner_frames=1646,workers=4,temperature=.05,coefficient=.5,
          continue_after_pilot=proceed,fits={})
info['data']='11967f0e89651c8594ca2752ced7ba096112b9de'
for seed in ([19,37,71] if proceed else [19]):
    old='D'+('' if seed==19 else str(seed))+'_flat'
    cfg=read(prior/old/'run.json')
    for arm in allarms:
        tag='J%d_%s'%(seed,arm)
        folder=out/tag
        assert (out/(tag+'.status')).read_text().strip()=='0'
        run=read(folder/'run.json')
        fit=read(folder/'fit.json')
        assert fit['meta']==run==dict(cfg,arm=arm) and fit['complete']
        h=digest(folder/'best.pt')
        assert inner['locked'][tag]==dict(step=fit['best']['step'],best=h)
        info['fits'][tag]=dict(best=h,last=digest(folder/'last.pt'),timing=read(folder/'timing-0.json'))
        emit(tag+'/run',run)
        emit(tag+'/fit',fit)
        for k in ('pool','actual-16'):
            f=folder/(k+'.json')
            if f.is_file():
                d=read(f)
                if k=='pool':
                    assert d['locked'][tag]==h
                else:
                    assert d['arm']==tag and not any(d['live_minus_batched'].values())
                emit(tag+'/'+k,d)
emit('runs',info)
