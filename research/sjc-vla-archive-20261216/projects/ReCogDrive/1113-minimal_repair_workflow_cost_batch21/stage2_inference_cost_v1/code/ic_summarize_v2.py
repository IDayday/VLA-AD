"""Independent deployment statistics, interval unions and measured pool ledger."""
from ic_common_v2 import *
import csv
import numpy as np


def union(intervals):
    spans=sorted((float(a),float(b)) for a,b in intervals if b>a)
    result=[]
    for a,b in spans:
        if result and a<=result[-1][1]:result[-1][1]=max(result[-1][1],b)
        else:result.append([a,b])
    return result


def length(spans):return sum(b-a for a,b in union(spans))


def subtract(spans,remove):
    result=union(spans)
    for c,d in union(remove):
        updated=[]
        for a,b in result:
            if d<=a or c>=b:updated.append([a,b]);continue
            if a<c:updated.append([a,c])
            if d<b:updated.append([d,b])
        result=updated
    return result


def intervals(row):
    total=float(row['end_to_end_ms']);groups={}
    for label,a,b in row['intervals']:
        groups.setdefault(label,[]).append([max(0.,a),min(total,b)])
    groups={k:union(v) for k,v in groups.items()}
    # The visual hook is a child of the full backbone interval. It is not
    # concurrency. Remove that duplicate before measuring genuine overlap.
    if 'recogdrive_vlm' in groups:
        groups['recogdrive_vlm_without_visual']=subtract(groups.pop('recogdrive_vlm'),groups.get('recogdrive_visual',[]))
    all_spans=[s for spans in groups.values() for s in spans]
    covered=length(all_spans)
    return dict(per_stage_ms={k:length(v) for k,v in groups.items()},
        overlap_ms=sum(length(v) for v in groups.values())-covered,
        covered_union_ms=covered,unattributed_ms=max(0.,total-covered),spans=groups)


def stats(values):
    a=np.asarray(values,dtype=np.float64)
    assert len(a) and np.isfinite(a).all()
    return dict(mean=float(a.mean()),P50=float(np.median(a)),P95=float(np.quantile(a,.95)),minimum=float(a.min()),maximum=float(a.max()))


def paired_CI(actual,reference):
    # Resample scenes, each retaining all five timing repeats. This estimates
    # panel/runtime variation, not independence of cards, models or trials.
    rng=np.random.default_rng(2026111401);d=np.asarray(actual)-np.asarray(reference)
    values=d.mean(1);draw=rng.integers(0,len(values),(2000,len(values)))
    return dict(mean_delta_ms=float(values.mean()),scene_paired_mean_95pct=np.quantile(values[draw].mean(1),[.025,.975]).tolist(),
        unit='scene, all five repetitions retained',not_model_quality_or_training_seed_CI=True)


def allocation(task):
    path=POOL/'tasks'/(task+'.json');spec=read(path)
    begin=POOL/'claims'/task/'STARTED.json';end=POOL/'results'/(task+'.json')
    if not begin.exists():return None
    assert end.exists(),('Wait for completed benchmark tasks',task)
    a,b=read(begin),read(end);start=datetime.datetime.fromisoformat(a['time']);finish=datetime.datetime.fromisoformat(b['time'])
    seconds=(finish-start).total_seconds();assert seconds>=0
    node=a['owner']['node'];guard=B21/'resources/no_fill_measurements_v1'/node/(task+'_COST.json')
    guarded=read(guard) if guard.exists() else None
    if b['status']=='COMPLETE':
        assert guarded and guarded['returncode']==0
        assert spec['exclusive'] and a['allocation']['exclusive']
    return dict(task=task,status=b['status'],start=a['time'],end=b['time'],node=node,
        wall_seconds=seconds,GPU_hours=seconds*spec['resources']['gpus']/3600,
        reserved_CPU_hours=seconds*spec['resources']['cpus']/3600,
        resources=spec['resources'],spec=ref(path),started=ref(begin),ended=ref(end),
        no_fill_guard=ref(guard) if guarded else None,exclusive=spec['exclusive'],
        measured_child_seconds=guarded['measured_child_wall_seconds'] if guarded else None,
        fill_quiescence_wait_seconds=guarded['fill_quiescence_wait_seconds'] if guarded else None)


def ledger():
    rows=[];pending=[]
    for path in sorted((POOL/'tasks').glob('b21_s2_infer_*.json')):
        d=read(path);assert d['group']==GROUP
        if (POOL/'results'/(path.stem+'.json')).exists():
            item=allocation(path.stem)
            if item:rows.append(item)
        else:pending.append(path.stem)
    current=os.getenv('COMPUTE_POOL_TASK')
    assert all(t==current for t in pending),('Scientific dependencies still pending',pending,current)
    # Read actual public fill claims, including claims predating this study.
    # No timestamp/m-time heuristic may hide a long-running earlier fill.
    fills=[]
    for folder in (POOL/'claims').glob('idlefill_*'):
        p=folder/'STARTED.json'
        if not p.exists():continue
        start=read(p);endfile=POOL/'results'/(folder.name+'.json')
        end=read(endfile) if endfile.exists() else None
        fills.append((folder.name,start,end,p,endfile))
    overlaps=[]
    for r in rows:
        if r['status']!='COMPLETE':continue
        a=datetime.datetime.fromisoformat(r['start']);b=datetime.datetime.fromisoformat(r['end'])
        for ident,start,end,p,q in fills:
            if start['owner']['node']!=r['node']:continue
            c=datetime.datetime.fromisoformat(start['time']);d=datetime.datetime.fromisoformat(end['time']) if end else datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
            if max(a,c)<min(b,d):overlaps.append(dict(measurement=r['task'],fill=ident,start=ref(p),end=ref(q) if end else None))
    assert not overlaps,overlaps
    done=dict(tasks=len(rows),GPU_hours=sum(v['GPU_hours'] for v in rows),
        reserved_CPU_hours=sum(v['reserved_CPU_hours'] for v in rows),task_wall_seconds_sum=sum(v['wall_seconds'] for v in rows))
    return dict(status='PASS_B21_S2_COMPLETED_POOL_ALLOCATION_AND_NO_FILL',time=stamp(),tasks=rows,totals=done,
        no_fill_public_claims_checked=len(fills),overlapping_fill_allocations=overlaps,
        all_successful_jobs_exclusive_and_wrapped=True,
        current_CPU_reporting_task_excluded_until_actual_finish=current,
        reservation_is_not_actual_CPU_busy_time_or_monetary_bill=True,
        DSW_engineering_time_not_fully_metered_not_claimed_zero=True,
        fill_never_counted_as_scientific_work=True,first_stage_costs_excluded=True)


def run():
    assert length([[0,5],[3,9]])==9
    assert subtract([[0,10]],[[2,4],[6,8]])==[[0,2],[4,6],[8,10]]
    p=read(ROOT/'manifests/PROTOCOL.json');qa=read(ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json')
    fp=read(ROOT/'acceptance/PROFILES_FULL_128_V1.json');startup=read(ROOT/'startup/formal/COMPLETE.json')
    assert qa['status']=='PASS_B21_S2_ALL_RAW_TIMINGS_CANDIDATES_AND_TRUE_V2'
    assert fp['status']=='PASS_B21_S2_ALL128_ACTUAL_OPTIMIZED_GRAPH_COVERAGE_AND_TRUE_V2'
    assert len(startup['sources'])==16
    models=[];panels={};repetition_rows=[];stage_rows=[];flop_rows=[]
    startup_all=[read(s['path']) for s in startup['sources']]
    for route in ROUTES:
        rows=read(ROOT/'timing_v2/formal/card00'/route/'TIMINGS.json')['rows']
        done=read(ROOT/'timing_v2/formal/card00'/route/'COMPLETE.json');parsed=[intervals(r) for r in rows]
        profiles=next(x for x in fp['models'] if x['route']==route)
        matrix=np.empty((128,5));where={i:j for j,i in enumerate(p['main_indices'])}
        for row in rows:matrix[where[row['index']],row['repetition']]=row['end_to_end_ms']
        panels[route]=matrix
        stages=[]
        for label in sorted({k for v in parsed for k in v['per_stage_ms']}):
            item=dict(route=route,label=label,**stats([v['per_stage_ms'].get(label,0.) for v in parsed]))
            item['mean_share_of_request_percent']=100*item['mean']/np.mean(matrix);stages.append(item);stage_rows.append(item)
        flop_stages=[]
        for label in profiles['rows'][0]['stages']:
            item=dict(route=route,label=label,
                matrix_FLOPs=stats([v['stages'][label]['registered_matrix_FLOPs'] for v in profiles['rows']]),
                scalar_estimate_FLOPs=stats([v['stages'][label]['scalar_estimated_FLOPs'] for v in profiles['rows']]),
                total=stats([v['stages'][label]['model_algorithmic_FLOPs'] for v in profiles['rows']]))
            flop_stages.append(item);flop_rows.append(dict(route=route,label=label,
                matrix_TFLOP=item['matrix_FLOPs']['mean']/1e12,scalar_TFLOP=item['scalar_estimate_FLOPs']['mean']/1e12,total_TFLOP=item['total']['mean']/1e12))
        representative=min(rows,key=lambda r:abs(r['end_to_end_ms']-np.median(matrix)))
        cold=[read(s['path'])['summary'] for s in profiles['first_request_sources']]
        rep=[]
        for k in range(5):
            rr=dict(route=route,repetition=k,**stats(matrix[:,k]));rep.append(rr);repetition_rows.append(rr)
        samples=[v for v in startup_all if v['route']==route]
        assert samples and all(v['hardware']['device']==done['hardware']['device'] for v in samples)
        initialization=samples[0]
        for v in samples:
            assert v['constant_projection_bytes']==initialization['constant_projection_bytes']
            assert v['constant_projection_FLOPs']==initialization['constant_projection_FLOPs']
        main=dict(route=route,timing=stats(matrix.ravel()),peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
            peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in rows),stages=stages,FLOP_stages=flop_stages,
            FLOPs=profiles['per_request'],interpolation_upper_bound=profiles['maximum_interpolation_upper_bound'],
            registered_matrix_FLOPs=stats([v['registered_matrix_FLOPs'] for v in profiles['rows']]),
            scalar_estimate_FLOPs=stats([v['scalar_estimated_FLOPs'] for v in profiles['rows']]),
            residual_scalar_FLOPs=stats([v['covered_model_algorithmic_FLOPs']-sum(x['model_algorithmic_FLOPs'] for x in v['stages'].values()) for v in profiles['rows']]),
            overlap=stats([v['overlap_ms'] for v in parsed]),unattributed=stats([v['unattributed_ms'] for v in parsed]),
            storage_read=stats([r['storage_read_ms'] for r in rows]),consumer_input_wait=stats([r['input_wait_ms'] for r in rows]),
            read_start_to_output_with_prefetch_lead=stats([r['file_read_to_host_output_ms'] for r in rows]),
            consumer_wait_to_host_output=stats([r['consumer_wait_to_host_output_ms'] for r in rows]),
            prefetch_lead=stats([r['prefetch_lead_ms'] for r in rows]),
            DINO_ready_before_candidate_branch_fraction=float(np.mean([max((b for name,a,b in r['intervals'] if name=='drivor_visual'),default=0.)<=max((b for name,a,b in r['intervals'] if name=='candidate_behavior'),default=0.) for r in rows])),
            representative=representative,repetitions=rep,hardware=done['hardware'],parameter_counts=rows[0]['parameter_counts'],
            first_request_FLOPs=stats([v['model_algorithmic_FLOPs'] for v in cold]),
            initialization=initialization,all_initialization_sources=[ref(ROOT/'startup/formal'/f'card{v["rank"]:02}'/route/'COMPLETE.json') for v in samples],
            measured_constant_projection_bytes=initialization['constant_projection_bytes'],
            one_time_constant_projection_FLOPs=initialization['constant_projection_FLOPs'],
            source=ref(ROOT/'timing_v2/formal/card00'/route/'COMPLETE.json'))
        models.append(main)
    base=models[0];main=models[1]
    for m in models:
        for label,refmodel in [('IL_BASE',base),('K32_MAIN',main)]:
            m['relative_to_'+label]=dict(P50_delta_ms=m['timing']['P50']-refmodel['timing']['P50'],
                P50_ratio=m['timing']['P50']/refmodel['timing']['P50'],
                FLOPs_delta=m['FLOPs']['mean']-refmodel['FLOPs']['mean'],FLOPs_ratio=m['FLOPs']['mean']/refmodel['FLOPs']['mean'],
                timing_mean_scene_paired=paired_CI(panels[m['route']],panels[label]))
    sources=[ROOT/'acceptance/TIMINGS_TRUE_EPDMS_V1.json',ROOT/'acceptance/PROFILES_FULL_128_V1.json',ROOT/'startup/formal/COMPLETE.json',ROOT/'manifests/PROTOCOL.json']
    costs=ledger();save(ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json',costs)
    # Persist stage-one report hash as a preservation gate, not a new result.
    source1=read(ROOT/'manifests/STAGE1_PRESERVATION_V1.json')
    assert all(ref(s['path'])==s for s in source1['sources'])
    output=dict(status='PASS_B21_S2_THREE_ROUTE_STATISTICS_COVERAGE_AND_COSTS',time=stamp(),models=models,
        replicas=qa['replicas'],reproduction=qa['reproduction'],timing_gate=ref(sources[0]),profile_gate=ref(sources[1]),
        scientific_sources=[ref(s) for s in sources],costs=ref(ROOT/'analysis/POOL_COST_AND_NO_FILL_V2.json'),
        all_source_array_shapes_fixed_in_actual_128_examples=True,per_request_not_times_5_or_16=True,
        no_fill_guard_complete=True,primary_card_zero_not_fastest=True,
        actual_hardware_FLOPs_not_measured=True,scalar_estimates_and_interpolation_bound_separate=True,
        stage1_preservation=ref(ROOT/'manifests/STAGE1_PRESERVATION_V1.json'))
    save(ROOT/'analysis/SUMMARY_V2.json',output)
    for name,rows in [('stage_time',stage_rows),('stage_FLOPs',flop_rows),('repeat_times',repetition_rows)]:
        path=ROOT/'analysis'/(name+'_V2.csv')
        with path.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('B21_S2_STATISTICS_AND_NO_FILL_AUDIT_PASS',[(m['route'],m['timing']['P50'],m['FLOPs']['mean']/1e12) for m in models],flush=True)


if __name__=='__main__':run()
