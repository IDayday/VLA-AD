"""Independent full-panel arithmetic, trajectory, candidate and true-v2 audits."""
from ic_common_v2 import *
from ic_profile_review_v1 import review_counts
import argparse

def metric_init():
    sys.path[:0]=[str(B16/'frozen/train_v1'),str(SUP/'code')]
    import stage2_raw_cost_v3 as source
    source.ROOT=ROOT
    source.metric_initializer()
    global metric_source
    metric_source=source

def metric_one(item):
    import numpy as np
    label,index,actual,reference=item
    result=metric_source.metric_case((index,np.asarray(actual),np.asarray(reference)))
    return dict(label=label,**result)

def official(items):
    import concurrent.futures,multiprocessing
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(12,mp_context=multiprocessing.get_context('spawn'),initializer=metric_init) as pool:
        for j,row in enumerate(pool.map(metric_one,items,chunksize=1)):
            rows.append(row)
            if j%32==0:progress(j+1,len(items),'S2_true_v2_'+items[0][0].split(':')[0])
    return rows

def profiles():
    import numpy as np
    p=read(ROOT/'manifests/PROTOCOL.json');models=[];metric_items=[]
    for route in ROUTES:
        root=ROOT/'profiles_v4/formal'/route;proof=read(root/'COMPLETE.json');rows=proof['rows']
        assert len(rows)==128 and sorted(r['index'] for r in rows)==sorted(p['main_indices'])
        gold=np.load(p['reference_sources'][route]['reference']['path']);lookup={int(i):j for j,i in enumerate(gold['indices'])}
        references=gold['trajectories'];choices=gold['choices'];reviewed=[];sources=[]
        for r in rows:
            i=r['index'];rank=p['main_indices'].index(i)%16
            path=root/f'rank{rank:02}/case{i:06d}.json';raw=read(path)
            assert all(raw[k]==v for k,v in r.items())
            total=[review_counts(c) for values in raw['full_total_counts'].values() for c in values]
            for values in raw['full_stage_counts'].values():
                for c in values:review_counts(c)
            count=sum(c['covered_model_algorithmic_FLOPs'] for c in total)
            upper=sum(c['interpolation_unresolved_arithmetic_upper_bound'] for c in total)
            assert count==r['total']['model_algorithmic_FLOPs'] and upper/count<.0001
            assert r['residual_registered_matrix_FLOPs']==0 and r['residual_scalar_estimated_FLOPs']>=0
            assert r['choice']==int(choices[lookup[i],0])
            errors=[]
            for label in ['reference_trajectory','profiled_trajectory','stage_profiled_trajectory']:
                error=float(abs(np.asarray(r[label])-references[lookup[i],0]).max());errors.append(error);assert error<2e-4
                actual=references[lookup[i]].copy();actual[0]=r[label]
                # Use exact-input identity for duplicates, but exercise the
                # official evaluator on at least one case per route/graph.
                if not np.array_equal(actual,references[lookup[i]]) or i==p['main_indices'][0]:
                    metric_items.append((route+':'+label,i,actual,references[lookup[i]]))
            reviewed.append(dict(index=i,covered_model_algorithmic_FLOPs=count,
                interpolation_unresolved_arithmetic_upper_bound=upper,
                registered_matrix_FLOPs=sum(c['registered_matrix_FLOPs'] for c in total),
                scalar_estimated_FLOPs=sum(c['estimated_scalar_FLOPs'] for c in total),
                maximum_trajectory_error=max(errors),choice_exact=True,
                stages=r['stages'],cache_hits=r['cross_KV_cache_hits'],
                constant_projection_cache_bytes=r['constant_projection_cache_bytes']))
            sources.append(ref(path))
        values=np.asarray([r['covered_model_algorithmic_FLOPs'] for r in reviewed],np.float64)
        summary=dict(mean=float(values.mean()),median=float(np.median(values)),P95=float(np.quantile(values,.95)),
            minimum=float(values.min()),maximum=float(values.max()))
        models.append(dict(route=route,requests=128,per_request=summary,rows=reviewed,
            maximum_interpolation_upper_bound=max(r['interpolation_unresolved_arithmetic_upper_bound'] for r in reviewed),
            source=ref(root/'COMPLETE.json'),counter_sources=sources,
            first_request_sources=[ref(root/f'rank{rank:02}/FIRST_REQUEST_COUNTS.json') for rank in range(16)]))
    metrics=official(metric_items)
    save(ROOT/'acceptance/PROFILES_FULL_128_V1.json',dict(status='PASS_B21_S2_ALL128_ACTUAL_OPTIMIZED_GRAPH_COVERAGE_AND_TRUE_V2',
        time=stamp(),models=models,official_profile_consistency=metrics,
        maximum_true_ePDMS_error=max(r['maximum_ePDMS_error'] for r in metrics),
        conditional_fixed_environment_comparison_not_full_TEST_reassessment=True,
        exact_input_identity_used_for_identical_duplicates=True,
        unchanged_actual_cache_and_affine_operations=True,
        compilation_disabled_only_in_counting_and_outputs_validated=True,
        not_hardware_instruction_FLOPs=True,interpolation_bound_explicit=True,
        DSW_review=ref(ROOT/'acceptance/DSW_PROFILE_V4_ACCEPTED.json')))
    print('B21_S2_ALL128_FLOPS_AND_TRUE_V2_ACCEPTED',flush=True)

def timing():
    import numpy as np
    p=read(ROOT/'manifests/PROTOCOL.json');replicas=[];primary=[];metric_items=[];seen=set();candidate_max=0.
    cfg=read(p['entries']['BASE33_F']['config']['path']);feedback=read(cfg['feedback'])
    all_base=np.load(feedback['arrays']['trajectories'],mmap_mode='r')
    assert all_base.shape==(115434,33,5,8,3)
    for card in range(16):
        rr=[]
        for route in ROUTES:
            folder=ROOT/'timing_v2/formal'/f'card{card:02}'/route;d=read(folder/'COMPLETE.json')
            assert d['scenes']==128 and d['requests']==640 and d['variant']==p['variants'][route]
            assert d['no_profile_inside_timing'] and d['raw_JPEG_decode_every_request']
            z=np.load(d['validation']['path']);gold=np.load(p['reference_sources'][route]['reference']['path'])
            assert np.array_equal(z['indices'],gold['indices']) and np.array_equal(z['choices'],gold['choices'])
            assert np.array_equal(z['reference'],gold['trajectories'])
            error=float(abs(z['trajectories']-z['reference']).max());assert error<2e-4
            if route=='BASE33_F':
                candidates=z['Base33_all_candidates'];assert candidates.shape==(128,5,33,8,3)
                for j,i in enumerate(z['indices']):
                    expected=np.asarray(all_base[int(i)]).transpose(1,0,2,3)
                    gap=float(abs(candidates[j]-expected).max());candidate_max=max(candidate_max,gap);assert gap<2e-4
            for j,i in enumerate(z['indices']):
                actual=z['trajectories'][j];reference=z['reference'][j]
                identity=(route,int(i),actual.tobytes())
                if identity not in seen:
                    seen.add(identity);metric_items.append((route+':card'+str(card),int(i),actual,reference))
            rows=read(d['timings']['path'])['rows'];assert len(rows)==640
            assert {r['repetition'] for r in rows}==set(range(5))
            for rep in range(5):assert sorted(r['index'] for r in rows if r['repetition']==rep)==sorted(p['main_indices'])
            times=np.asarray([r['end_to_end_ms'] for r in rows]);assert np.isfinite(times).all()
            item=dict(route=route,card=card,P50_ms=float(np.median(times)),P95_ms=float(np.quantile(times,.95)),
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),
                maximum_trajectory_error=error,source=ref(folder/'COMPLETE.json'),
                timing_source=d['timings'],hardware=d['hardware'])
            rr.append(item)
            if card==0:primary.append(item)
        replicas.append(dict(card=card,models=rr))
    metrics=official(metric_items)
    main=next(r for r in primary if r['route']=='K32_MAIN');old=p['historical_values']['K32_MAIN']
    reproduction=dict(P50_relative=main['P50_ms']/old['P50_ms']-1,P95_relative=main['P95_ms']/old['P95_ms']-1,
        peak_allocated_GiB_delta=main['peak_allocated_bytes']/2**30-old['peak_GiB'])
    reproduction['within_predeclared_engineering_band']=(abs(reproduction['P50_relative'])<=.05 and
        abs(reproduction['P95_relative'])<=.05 and abs(reproduction['peak_allocated_GiB_delta'])<=max(old['peak_GiB']*.05,.25))
    save(ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json',dict(status='PASS_B21_S2_ALL_RAW_TIMINGS_CANDIDATES_AND_TRUE_V2',
        time=stamp(),primary=primary,replicas=replicas,reproduction=reproduction,
        official_true_metric_checks=metrics,unique_trajectory_checks=len(metric_items),
        identical_replica_trajectories_deduplicated_by_actual_bytes=True,
        maximum_true_ePDMS_error=max(r['maximum_ePDMS_error'] for r in metrics),
        maximum_Base33_all_candidate_error=candidate_max,
        all_choices_exact_all_five_noises=True,all_Base33_candidate_noises_validated=True,
        no_new_full_TEST_score_claim=True,not_a_hardware_peak_FLOP_per_second_measurement=True,
        primary_card_predeclared_zero=True,all_replicas_retained_no_fastest_card_selection=True))
    print('B21_S2_SAME_CARD_THREE_ROUTES_FULL_METRIC_ACCEPTED',reproduction,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['profiles','timing']);a=p.parse_args();globals()[a.mode]()
