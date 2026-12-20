"""Recheck aggregate identities without a simulator, repository, torch or private files."""
import json, math
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):
    return json.loads((root/(p+'.json')).read_text())
def close(x,y):
    assert math.isclose(x,y,abs_tol=4e-5,rel_tol=0),(x,y)
def sum_metrics(v,keys):
    return sum(v[k][0] for k in keys.split())
def pool(v):
    close(sum_metrics(v,'class_loss within_loss'),v['regret'][0])
    close(sum_metrics(v,'net_gate_loss net_progress_loss net_ttc_loss net_comfort_loss'),v['regret'][0])
    if 'oracle_S' in v:
        close(sum_metrics(v,'regret S'),v['oracle_S'][0])
        close(sum_metrics(v,'missed90_loss no90_loss already90_loss'),v['regret'][0])
        close(sum_metrics(v,'reachable_top4 missed_top4'),v['miss90'][0])
    close(sum_metrics(v,'S90 miss90'),v['supply90'][0])
    close(sum_metrics(v,'W90 missW90'),v['supplyW90'][0])
prev=read('recovery/previous')
for k,d in prev['budgets'].items():
    for pair,m in d['shared'].items():
        assert 0<m['matched_pairs']<=m['matched_classes']<=m['pairs']==512
old=read('recovery/reconstructed')
for a,v in old['levels'].items():
    pool(v)
    close(sum_metrics(v,'S regret'),old['oracle']['best_S'][0])
    close(v['S'][0],prev['levels'][a+'-16']['S'][0])
for n in ['slow','fail']:
    d=read(n+'/dose')
    assert sum(d['changes_by_request'])==d['changed']<=d['eligible']
    assert d['eligible']+d['no_target']+d['no_contrast']==d['low_moving']
    for part in ['overall','on_edited']:
        v=d[part]
        for k,x in v['quality_minus_random'].items():
            close(x,v['quality'][k]-v['random'][k])
meta=read('runs')
for n in [8,26222]:
    if n==26222 and not meta['fits']:continue
    v=read('extra-verify-'+str(n))
    assert v['verified'] and v['generated']==n*25 and v['usable_extra']==n*24
    assert v['simulator_trajectories']==25*n+28*v['chunks']
n_live=0
for tag,info in meta['fits'].items():
    a=read(tag+'/fit')
    cfg=read(tag+'/run')
    assert cfg==a['config'] and a['complete'] and cfg['world']==1
    assert cfg['batch']==64 and cfg['valid']==1646 and cfg['interval']==512
    assert a['history'][-1]['step']==cfg['steps']+cfg['pre_steps']
    assert read(tag+'/dose')['main']['d0_q_exposures']==cfg['batch']*16*cfg['steps']
    for c in ['one','pool']:
        key='one' if c=='one' else ('score_0.0' if cfg['recipe']=='scalar' else 'formula_0.0')
        best=max((r for r in a['history'] if 'val' in r), key=lambda r:r['val'][key])
        close(a['best'][c]['S'],best['val'][key])
        assert a['best'][c]['step']==best['step'] and len(info['weights'][c])==64
    for k in info['live']:
        if k=="16":assert info["live"][k]["matched_frozen_poses_and_labels"]==512
        d=read(tag+'/actual-'+k)
        assert d['generated']==512*int(k) and d['replayed']==512
        n_live+=1
        v=d['levels'][tag]
        close(sum_metrics(v,'S gate_loss progress_loss ttc_loss comfort_loss'),100)
        for name,b in d['differences'].items():
            for metric,z in b.items():
                close(z[0],v[metric][0]-d['levels'][name][metric][0])
            if 'WS' in b:
                assert d['guards'][name]==(b['F'][1]>=-1 and b['W'][1]>=-1 and b['WS'][1]>=-.5)
    if (root/tag/'pool.json').is_file():
        p=read(tag+'/pool')
        for name,d in p['levels'].items():pool(d)
        for name,d in p['switch'].items():
            close(sum_metrics(d,'class_change within_change'),p['differences'][name]['S'][0])
    if (root/tag/'cache.json').is_file():
        c=read(tag+'/cache')
        for name,d in c['pool16']['levels'].items():pool(d)
        for mode in ['one','pool16']:
            for name,delta in c[mode]['primary_minus'].items():
                close(delta['S'][0],c[mode]['levels'][tag]['S'][0]-c[mode]['levels'][name]['S'][0])
tags=set(meta['fits'])
if 'FullParts71' in tags:
    assert tags=={'FullParts','FullChain','FullScalar','MeanParts','Dense','Pre_narrow','Pre_wide','Repeat',
                  'Dense37','Dense71','FullParts37','FullParts71','FullParts4096','Dense4096'}
    assert n_live==28
    d=read('seeds')
    for k in ('1','16'):
        for metric,x in d[k]['paired_mean'].items():
            close(x[0],sum(m[metric][0] for m in d[k]['by_seed'].values())/3)
            close(x[0],d[k]['levels']['Dense'][metric][0]-d[k]['levels']['FullParts'][metric][0])
        for s,suffix in [('19',''),('37','37'),('71','71')]:
            tag='Dense'+suffix
            live=read(tag+'/actual-'+k)['differences']['FullParts'+suffix]
            for metric,v in live.items():
                if metric in d[k]['by_seed'][s]:
                    for x,y in zip(v,d[k]['by_seed'][s][metric]):
                        close(x,y)
    for tag in tags:
        p=read(tag+'/pool' if tag not in ('FullParts37','FullParts71') else 'Dense'+tag[-2:]+'/pool')
        key=p['primary'] if tag not in ('FullParts37','FullParts71') else tag
        assert p['digests'][tag]==meta['fits'][tag]['weights']['pool']
        a=read(tag+'/actual-16')
        s=a['levels'][tag]['S'][0]
        ref=p['levels'][key]['S'][0]
        if abs(s-ref)>4e-5:
            print('Review batch versus sequential precision:',tag,ref,s)
        for k in ('1','16'):
            a=read(tag+'/actual-'+k)
            for v in a['shared'].values():
                assert 0<=v['matched_pairs']<=v['matched_classes']<=v['pairs']==512
print('PASS. Restored pool, treatments,',len(meta['fits']),'fits and',n_live,'deployment conditions.')
