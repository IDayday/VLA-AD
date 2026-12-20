"""Verify the public summary only. The raw experiment requires private inputs."""
import json,math
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/(name+'.json')).read_bytes())
def close(a,b):
    assert math.isclose(a,b,rel_tol=0,abs_tol=2e-5),(a,b)
p=read('paired')
integrity=read('integrity')
cache=read('cache')
curves=read('curves')
assert len(curves)==18
for name,fit in curves.items():
    c=fit['validation_S_MSE']
    assert len(c)==len(fit['train_objective'])==24
    assert fit['top1']['epoch']==1+max(range(24),key=lambda i:(c[i][0],-c[i][1]))
    assert fit['error']['epoch']==1+max(range(24),key=lambda i:(-c[i][1],c[i][0]))
    for rule in ('top1','error'):
        assert len(fit[rule]['sha256'])==64
n=m=0
for k in (1,8,16):
    d=read('direct-'+str(k))
    r=cache['one' if k==1 else 'pool'+str(k)]
    close(r['stopping_only']['S'][0],r['levels']['mse']['S'][0]-r['levels']['mse_error']['S'][0])
    for arm in ('direct','mse','rank'):
        label=arm+'-'+str(k)
        info=integrity[label]
        assert info['keys']==[91,137] and info['world']==32 and info['frames']==256
        assert info['generated']==512*k and info['scored']==512
        n+=info['generated']
        m+=info['scored']
        if k==1:
            assert info['legacy_same_request_frames']>0 and info['legacy_max_abs_pose']==info['legacy_max_abs_score']==0
        else:
            a=r['levels'][arm]
            close(a['class_loss'][0]+a['within_loss'][0],r['levels']['oracle_S']['S'][0]-a['S'][0])
        for key,v in d['levels'][arm].items():
            for x,y in zip(v,p['levels'][label][key]):
                close(x,y)
        for other,metrics in p['deltas'][label].items():
            for key,v in metrics.items():
                close(v[0],p['levels'][label][key][0]-p['levels'][other][key][0])
            if other in ('V3','D0','FullR'):
                expected=all(metrics[key][1]>=limit for key,limit in [('F',-1),('W',-1),('WS',-.5)])
                assert p['protected'][label][other]['passed']==expected
        if arm!='direct':
            for x,y in zip(d['direct_minus'][arm]['S'],p['deltas']['direct-'+str(k)][label]['S']):
                close(x,y)
assert n==38400 and m==4608
assert len(read('inputs')['prior_curves'])==15
for file in ('selection','selection_fair'):
    close(read(file)['one_call_held16']['D0']['levels']['S'][0],cache['one']['levels']['D0']['S'][0])
print('PASS 18 fits, 36 checkpoints, 9 live conditions,',n,'generations,',m,'replays')
