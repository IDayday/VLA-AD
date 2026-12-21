"""Read public aggregates only. Raw pool hashes were asserted during the private replay."""
import json
from pathlib import Path
from math import isclose
here=Path(__file__).resolve().parent
def read(f):return json.loads((here/f).read_text())
def near(x,y):assert isclose(x,y,abs_tol=1e-4),(x,y)
dev=read('dev-parent.json')
assert dev['parent_sha']==read('dense/parent.json')['checkpoint'] and not dev['weights']
assert dev['parent']['random_S'][0] <= 57.0957
near(dev['parent']['S'][0],88.80283)
for tier,name,ref in [('pilot','FullParts',89.08834),('dense','Dense4096',90.88212)]:
    raw=read(tier+'/parent.json')
    assert raw['reference']==name and raw['logs']==20 and raw['frames']==1646
    s=raw['levels']
    near(s['S'][0],ref)
    near(s['S'][0],read('../noisemap23-scorer-results/'+name+'/fit.json')['best']['pool']['S'])
    near(s['random_S'][0],54.50423)
    near(s['oracle_S'][0],97.16580)
    for data in [s,dev['parent']]:
        near(data['oracle_S'][0]-data['S'][0],data['regret'][0])
        assert data['random_S'][0]<data['S'][0]<data['oracle_S'][0]
        assert data['pair_parent80'][0]<data['pair_polar'][0]
        assert 0 < data['pair_parent80_support'][0] <= 100
    print(name,s['S'][0],s['pair_parent80'][0])
print('PASS')
cam=read('pilot/camera.json')
assert (cam['rows'],cam['images'],cam['views'],cam['irregular_rows'])==(8192,45862,6,26)
assert cam['grid']==[6,10,1024] and cam['mean_abs_change']>0 and cam['checked']==24
assert cam['distinct_per_sample']==6 and cam['dt_range'][0]>.45 and cam['dt_range'][1]<1.05
print('Pilot input audit PASS')
for tier,file,steps,seeds in [('pilot','inner-19.json',2048,[19]),('dense','inner-19.json',4096,[19])]:
    if not (here/tier/file).exists():
        print('No completed new fit summary in',tier)
        continue
    d=read(tier+'/'+file)
    ref=read(tier+'/parent.json')
    runs=read(tier+'/runs.json')
    arms='state vlm current history visual sides'.split()
    assert d['seeds']==seeds and d['reference_sha']==ref['checkpoint']
    assert d['frames']==1646 and d['logs']==20 and set(d['levels'])==set(arms+['parent'])
    assert set(d['locked'])==set(runs)=={f'{k}-{s}' for k in arms for s in seeds}
    assert d['visual']==read(tier+'/camera.json')['identity']
    near(d['levels']['parent']['S'][0],ref['levels']['S'][0])
    for k,record in runs.items():
        f=read(tier+'/'+k+'/fit.json')
        assert f['complete'] and f['step']==steps and [h['step'] for h in f['history']]==list(range(512,steps+1,512))
        assert f['best']['step']==max(f['history'],key=lambda h:h['S'])['step']
        assert f['meta']['visual']==d['visual'] and f['meta']['mask'] is None
        assert record['best']==d['locked'][k] and record['time']['seconds']>0
        near(f['best']['S'],d['by_seed'][k])
    for arm in arms:
        a=d['levels'][arm]
        near(a['S'][0],sum(d['by_seed'][f'{arm}-{s}'] for s in seeds)/len(seeds))
        near(a['delta'][0],a['gained'][0]-a['given_back'][0])
        near(a['delta'][0],sum(a[k][0] for k in ['rescue_delta','mid_delta','rest_delta']))
    for name,delta in d['deltas'].items():
        a,b=(d['levels'][k] for k in name.split('_minus_'))
        for key,val in delta.items():
            if val is None:continue
            near(val[0],a[key][0] if key.endswith('_support') else a[key][0]-b[key][0])
    print(tier,'PASS',len(runs))
full=read('dense/camera.json')
assert full['tower']==cam['tower'] and full['grid']==cam['grid']
assert (full['rows'],full['images'],full['views'],full['irregular_rows'])==(34414,152488,6,81)
assert full['mean_abs_change']>0 and full['distinct_per_sample']==6
print('Dense input audit PASS')
receipt=read('dense/inner-19.json')
for name,stats in read('dense/decision.json').items():
    lv=receipt['levels'][name]
    near(stats['selected'][0],lv['S'][0])
    near(stats['bias_winner'][0],lv['bias'][0])
    near(stats['bias_excess'][0],stats['bias_winner'][0]-stats['bias_all'][0])
    assert stats['selected'][0]<=stats['top2_oracle'][0]<=stats['top4_oracle'][0]<=lv['oracle_S'][0]
dc=read('dev-camera.json')
assert (dc['rows'],dc['images'],dc['irregular_rows'],dc['tower'])==(256,1462,0,cam['tower'])
for arm in ('current','history'):
    z=read('dev-exploratory-'+arm+'.json')
    assert z['seeds']==[19] and z['arm']==arm and z['visual']==dc['identity']
    assert z['weights']=={arm+'-19':receipt['locked'][arm+'-19']}
    assert z['parent_sha']==dev['parent_sha'] and z['parent']==dev['parent']
    for k,val in z['delta'].items():
        if val is not None:near(val[0],z['levels'][k][0] if k.endswith('_support') else z['levels'][k][0]-z['parent'][k][0])
    near(z['delta']['S'][0],z['levels']['gained'][0]-z['levels']['given_back'][0])
    assert z['delta']['S'][1]<0<z['delta']['S'][2] and z['delta']['pair_TTC_gate'][1]>0
    assert all(z['delta'][k][1]<floor for k,floor in [('F',-1),('W',-1),('WS',-.5)])
print('Ranking, seed 19 panel and checkpoint checks PASS')
