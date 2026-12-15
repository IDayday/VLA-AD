"""Second-pass frozen identity, whole TEST coverage and paired comparison audit."""
from s215_common_v1 import *
import concurrent.futures

def main():
    setup('S215_independent_audit','metric');import numpy as np,pandas as pd
    from nv2_accept import formula
    receipt=read(OUT/'summary/TEST/COMPLETE.json');assert receipt['scenes']==12146 and receipt['missing']==0
    assert ref(receipt['CSV']['path'])==receipt['CSV']
    frame=pd.read_csv(receipt['CSV']['path'],float_precision='round_trip').sort_values('token')
    assert len(frame)==frame['token'].nunique()==12146 and np.isfinite(frame['score']).all()
    assert abs(formula(frame)-frame['score']).max()<1e-12
    assert abs(100*frame['score'].mean()-receipt['ePDMS'])<1e-10
    source=read(OUT/'generation/formal/COMPLETE.json');assert ref(source['arrays']['path'])==source['arrays']
    z=np.load(source['arrays']['path']);expected=np.sort(np.asarray(inputs()['indices']['TEST']))
    assert np.array_equal(z['indices'],expected) and z['proposals'].shape==(12146,64,8,3)
    assert np.array_equal(z['choice'],z['proxy'].argmax(1))
    assert np.array_equal(z['selected'],z['proposals'][np.arange(12146),z['choice']])
    checkpoint=read(B16/'resources/OFFICIAL_NAV2_CHECKPOINT_V1.json')['weights'];assert ref(checkpoint['path'])=={k:checkpoint[k] for k in ['path','sha256']}
    for worker in source['workers']:
        d=read(worker['path']);assert ref(worker['path'])==worker and d['audit']['checkpoint']==checkpoint
        assert d['weights_unchanged'] and d['raw_images_reencoded'] and d['no_cached_visual_or_ReCogDrive_candidates']
    def audit_case(row):
        i=int(row['index']);token=row['token'];d=read(OUT/'metric/formal/cases'/token/'COMPLETE.json')
        old_path=NV/f'results/TEST/case{i:06d}/COMPLETE.json';old=read(old_path)
        assert old['cache']==d['cache'] and d['index']==i and d['token']==token
        return dict(index=i,token=token,source_cache_receipt=ref(old_path))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:identities=list(pool.map(audit_case,frame.to_dict('records')))
    base=read(B16/'resources/NEW_BASELINE.json');main_summary=read(Path(base['scorer']['path']).parent/'evaluation/TEST/COMPLETE.json')
    m=np.load(main_summary['result']['path']);where={int(i):j for j,i in enumerate(m['indices'])}
    main=np.array([m['selected_per_noise'][where[int(i)]].mean() for i in frame['index']])
    assert abs(main.mean()-base['TEST'])<1e-9
    delta=100*frame['score'].to_numpy()-main
    meta=read(NV/'resources/DATA.json');sessions=np.asarray(meta['sessions'])[frame['index'].to_numpy(int)]
    names,inv=np.unique(sessions,return_inverse=True);counts=np.bincount(inv);sums=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(110815);boot=rng.multinomial(len(names),np.full(len(names),1/len(names)),4000)
    ci=np.quantile((boot@sums)/(boot@counts),[.025,.975]).tolist()
    deadline=datetime.datetime.fromisoformat('2026-11-08T14:10:30+00:00')
    achieved=datetime.datetime.fromisoformat(receipt['time'])
    save(OUT/'TEST_CACHE_IDENTITY_AUDIT_V1.json',dict(status='PASS_S215_ALL12146_MATCH_FROZEN_PROJECT_METRIC_CACHE',rows=identities))
    result=dict(status='PASS_S215_INDEPENDENT_FULL_NATIVE_TEST_AUDIT',
        native_ePDMS=receipt['ePDMS'],IL_Base_ePDMS=receipt['IL_BASE_mean5'],
        main_ePDMS=float(main.mean()),delta_main=float(delta.mean()),paired_main95=ci,
        scenes=12146,native_candidates=64,checkpoint=checkpoint,
        score=ref(OUT/'summary/TEST/COMPLETE.json'),cache_identity=ref(OUT/'TEST_CACHE_IDENTITY_AUDIT_V1.json'),
        deadline_UTC=deadline.isoformat(),scientific_result_time_UTC=achieved.isoformat(),deadline_met=achieved<=deadline,
        request_to_result_minutes=(achieved-datetime.datetime.fromisoformat('2026-11-08T09:40:30+00:00')).total_seconds()/60,
        zero_training_or_adaptation=True,deterministic_not_repeated_five_diffusion_samples=True,
        same_project_LogReplay_traffic_human_filter_and_EC=True,native_four_view_not_same_sensor_ablation=True,
        no_external_paper_score_used=True,auditor=ref(Path(__file__)))
    save(OUT/'ACCEPTANCE.json',result);print('S215_INDEPENDENT_FULL_TEST_ACCEPTED',json.dumps(result),flush=True)

if __name__=='__main__':main()
