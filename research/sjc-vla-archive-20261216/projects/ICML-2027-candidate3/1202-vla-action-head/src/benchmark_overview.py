"""Distinguish owner-defined thresholds, opened outcomes and pending coverage across the six requested benchmarks."""
from datetime import datetime,timezone
from pack_labels import atomic_json
from residual_panel import ROOT,read,sha

NAV=ROOT/'results/benchmark-scoreboard/navsim.json'
OUT=ROOT/'results/benchmark-scoreboard/all-benchmarks.json'


def context(information):
    if 'persistent' in information:return 'persistent previous decisions'
    if 'official AgentInput' in information:return 'official independent requests'
    if 'raw sensor' in information:return 'four raw sensor snapshots'
    return 'frozen current-observation policies'


def main():
    scores=read(NAV);result={}
    for code,label in scores['metrics'].items():
        bounds={}
        for entry in scores['records']:
            if code not in entry['scores'] or entry['family']=='published reference':continue
            mode=context(entry['information']);x=entry['scores'][code]
            if mode not in bounds or x>bounds[mode]['score']:
                bounds[mode]={'score':x,'family':entry['family'],'policy':entry['policy'],'source':entry['evidence'][code],
                              'information':entry['information']}
        threshold=scores['preferred_thresholds'][code];fallback=scores['fallback_thresholds'][code]
        result[label]={'primary':True,'threshold':threshold,'operator':'>=','fallback':fallback,
             'observed_max_by_input':bounds,'protocols_reaching_preferred':[k for k,v in bounds.items() if v['score']>=threshold],
             'score_units':'0 to 100 points','source':sha(NAV)}
    hug=ROOT/'evidence/zero_wave/hug-opened.json'
    ext={'primary':True,'score_units':'0 to 1','threshold':.45,'operator':'>','required_gain_over_own_baseline':.02}
    if hug.exists():
        d=read(hug);r=d['results']['all'];a=r['scores']['action_head']['hdscore'];b=r['scores']['il_base']['hdscore']
        if d['status']!='PASS' or r['pairs']!=2180 or r['reconstructions']!=81:raise ValueError('Incomplete HUGSIM population')
        ext.update(status='FULL_NATIVE_RELEASE',method='frozen executed-topk three-seed front head',score=a,baseline=b,
                difference=a-b,paired_ci95=r['clustered_ci95']['hdscore'],passes=bool(a>.45 and a-b>=.02),source=str(hug.relative_to(ROOT)),
                source_sha256=sha(hug),paired_episodes=2180,configurations=436,independent_reconstructions=81)
    else:ext.update(status='PENDING_FULL_NATIVE_RELEASE')
    resume=ROOT/'evidence/resume-1204'
    spatial=resume/'transfer-audit/hug-spatial-release.json'
    if spatial.exists():
        s=read(spatial)['all']
        ext['four_frame_spatial']={'baseline':s['mean']['tracked']['hdscore'],
            'score':s['mean']['tracked-strict-history']['hdscore'],'difference':s['strict_minus_tracked']['hdscore'],
            'ci95':s['paired_reconstruction_ci95']['hdscore'],'pairs':s['pairs'],'source':str(spatial.relative_to(ROOT))}
    result['HUGSIM HD-Score']=ext
    result['NavSafe-∞ Driving Score']={'primary':True,'score_units':'benchmark points','threshold':50.,'operator':'>',
             'required_gain_over_own_baseline':3.,'status':'NO_NATIVE_RENDERER_ACCEPTANCE',
             'evidence':'notes/zero_navsafe-handoff.md'}
    alpa=ROOT/'evidence/zero_wave/alpa-opened.json'
    if (resume/'transfer-audit/alpa-opened.json').exists():
        alpa=resume/'transfer-audit/alpa-opened.json'
    result['AlpaSim scene score']={'primary':False,'threshold_non_alpamayo':.6,'threshold_alpamayo':.9,'operator':'>=',
            'scenarios':875,'original_episodes':5250,'status':'FULL_NATIVE_RELEASE' if alpa.exists() else 'PENDING_FULL_NATIVE_RELEASE',
            'source':str(alpa.relative_to(ROOT)) if alpa.exists() else 'evidence/zero_wave/alpa-automatic-dependency-audit.json'}
    paired=resume/'transfer-audit/alpa-paired.json'
    if paired.exists():
        d=read(paired)
        if (read(alpa)['status'],d['clips'],d['pairs'],d['rollouts'])!=('PASS',875,2625,5250):
            raise ValueError('Incomplete AlpaSim clip or pair coverage')
        a=d['arm_score']['action_head']
        result['AlpaSim scene score'].update(method='early frozen executed-topk K64',score=a,
            baseline=d['arm_score']['il_base'],difference=d['paired_score_delta'],paired_ci95=d['paired_score_ci95'],
            passes=bool(a>=.6),source_paired=str(paired.relative_to(ROOT)),seeds=d['seeds'])
    atomic_json(OUT,{'status':'PASS','utc':datetime.now(timezone.utc).isoformat(),'benchmarks':result,
       'interpretation':'Maxima describe available runs and do not select a deployable model. Protocols and release times are retained. The fallback is conditional; receiving formal native scores does not by itself demonstrate a new academic contribution.'})
    print([(n,v.get('protocols_reaching_preferred',v.get('passes',v.get('status')))) for n,v in result.items()],flush=True)


if __name__=='__main__':main()
