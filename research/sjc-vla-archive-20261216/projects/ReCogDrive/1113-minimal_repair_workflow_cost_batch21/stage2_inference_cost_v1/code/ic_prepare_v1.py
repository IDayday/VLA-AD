"""Freeze historical models, implementations and reference-only trajectories."""
from ic_common_v1 import *

def main():
    import numpy as np
    old=read(X/'deployment_final_v2/PROTOCOL.json')
    main=read(B16/'resources/NEW_BASELINE.json')
    entries={}
    for route,oldname in [('IL_BASE','IL_BASE'),('K32_MAIN','IL_K32_HIGHEST')]:
        entry=next(e for e in old['entries'] if e['name']==oldname)
        for key in ['config','auxiliary','scorer']:
            assert entry[key]==main[key] and ref(entry[key]['path'])==entry[key]
        entries[route]=dict(entry,name=route)
    base33=read(SUP/'deployment/S202_BASE33/PROTOCOL.json')
    entry=base33['entries'][0]
    cp=SUP/'configs/S202_BASE33_S20261027.json';cfg=read(cp)
    assert ref(cp)==entry['config'] and cfg['name']=='B16_S202_BASE33_S20261027'
    assert Path(entry['scorer']['path']).parent.name=='epoch4'
    entries['BASE33_F']=dict(entry,name='BASE33_F')
    sources={}; variants=dict(IL_BASE='batch_kv_overlap',K32_MAIN='affine',BASE33_F='fast_cached')
    for route in ROUTES:
        historical=(X/'deployment_final_v2/card00/formal'/('IL_K32_HIGHEST' if route=='K32_MAIN' else route)
            if route!='BASE33_F' else SUP/'deployment/S202_BASE33/card00/formal/S202_BASE33')
        d=read(historical/'COMPLETE.json');assert d['variant']==variants[route]
        z=np.load(d['validation']['path'])
        assert np.array_equal(z['indices'],old['main_indices']) and len(z['indices'])==128
        choices=z['choices'];choices=np.repeat(choices[:,None],5,axis=1) if choices.ndim==1 else choices
        assert choices.shape==(128,5) and z['reference'].shape==(128,5,8,3)
        p=ROOT/'references'/(route+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:np.savez(f,indices=z['indices'],choices=choices,trajectories=z['reference'])
        sources[route]=dict(historical=ref(historical/'COMPLETE.json'),reference=ref(p))
    code=[X/'code/runtime_perf.py',X/'code/affine_kv.py',X/'frozen/performance_v1/b13_deployment.py',
          SUP/'code/actual_candidate_runtime_v1.py',B16/'code/native_reference_runtime.py',SUP/'code/stage2_raw_cost_v3.py']
    save(ROOT/'manifests/PROTOCOL.json',dict(status='FROZEN_B21_S2_THREE_HISTORICAL_SINGLE_FRONT_ROUTES',time=stamp(),
        entries=entries,variants=variants,cases=old['cases'],main_indices=old['main_indices'],
        warm_indices=old['warm_indices'],repetitions=5,warmup_requests=32,
        source_protocol=ref(X/'deployment_final_v2/PROTOCOL.json'),source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
        reference_sources=sources,historical_code=[ref(p) for p in code],
        historical_values=dict(IL_BASE=dict(P50_ms=490.077327,P95_ms=500.966280,peak_GiB=5.107205),
            BASE33_F=dict(P50_ms=552.258742,P95_ms=561.163033,peak_GiB=5.127421),
            K32_MAIN=dict(P50_ms=581.686399,P95_ms=593.808401,peak_GiB=6.873602)),
        primary_card=0,replicas=16,card0_order=ROUTES,
        other_card_orders='cyclic rotation of [IL_BASE,K32_MAIN,BASE33_F] by card modulo3',
        no_training=True,no_reproduction_variant_search=True,reference_cache_never_timing_input=True,
        timing_primary_boundary='raw JPEG bytes and vehicle states available -> host trajectory',
        additional_boundary='actual prefetched file-read start -> host trajectory; includes prefetch lead/queue interval',
        disk_cache='ordinary OS page cache; not cleared or modified'))
    print('B21_S2_PROTOCOL_FROZEN',flush=True)

if __name__=='__main__':main()
