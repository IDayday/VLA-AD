"""Read accepted evidence only; normalize it without changing experiment assets."""
from pathlib import Path
import re
import json
import time
from s201_actual_matching_v1 import read as original_read,ref

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
X=B16.parent/'1106-il_v2_k32_cross_benchmark_evaluation'
POPS=['TRAIN','TUNE','TEST']
REPEAT_LABELS={
    'A1_FIRST':'跨会话打乱配对（首个构库种子）',
    'A3_FIRST':'大小匹配随机分组（首个构库种子）',
    'A4_FIRST':'全384维随机偏置、幅度匹配（首个构库种子）',
    'A6_DIRECT':'无扩散的直接候选读出',
    'K1_CENTER':'单个固定中心专家',
    'ACTUAL_FIXED':'实际轨迹＋匹配F，固定S0选择',
}

def read(path):
    for attempt in range(8):
        try:return original_read(path)
        except (OSError,json.JSONDecodeError):
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))

def optional(path):return read(path) if Path(path).exists() else None

def oracle_rows(record):
    return {row['population']:row.get('Oracle_ePDMS',row.get('per_execution_Oracle'))
            for row in record if row['population'] in POPS}

def normalized(path,label,group,**metadata):
    d=read(path);assert d['status'].startswith('PASS')
    pops=d['population_metrics']
    assert set(POPS)<=set(pops)
    return dict(label=label,group=group,receipt=ref(path),metrics={p:float(pops[p]['ePDMS']) for p in POPS},
                Oracle=oracle_rows(d.get('Oracle',[])),seed=d.get('seed'),dose=d.get('dose'),
                delta_main=d.get('main_TEST_delta'),CI=d.get('TEST_session_paired_95pct'),**metadata)

def load():
    baseline=read(B16/'resources/NEW_BASELINE.json');feedback=read(baseline['feedback']['path'])
    main=dict(label='冻结主方法 D48/K32/λ1',group='MAIN',receipt=ref(B16/'resources/NEW_BASELINE.json'),
              metrics={},Oracle=oracle_rows(feedback['rows']),seed=baseline['seed'],dose=baseline['dose'],
              dimension=48,K=32,delta_main=0.,CI=None)
    base=dict(label='IL Base',group='BASE',metrics={},Oracle={},seed=None,dose=None,delta_main=None,CI=None)
    for p in POPS:
        row=read(Path(baseline['scorer']['path']).parent/f'evaluation/{p}/COMPLETE.json')
        main['metrics'][p]=row['ePDMS'];base['metrics'][p]=row['Base_ePDMS']
    models=[];expected=[X/'resources/DETAILED_REPORT_ACCEPTANCE_V6.json']
    extra_node_review=B16/'resources/temporary_extra_four_20261108_v1'
    if (extra_node_review/'FIRST_WORK_MONITOR_TIMING_NOTE_V1.json').exists():
        expected.extend(extra_node_review/name for name in
                        ['FIRST_WORK_MONITOR_TIMING_NOTE_V1.json','FIRST_WORK_REVIEW_ACCEPTANCE_V1.json'])
    feedback_review_note=ROOT/'resources/STATIC_FEEDBACK_MONITOR_TIMING_NOTE_V1.json'
    if feedback_review_note.exists():
        expected.extend([feedback_review_note,
            ROOT/'resources/static_feedback_content_reviews_v1/COMPLETE.json'])
    graph=read(B16/'resources/LIBRARY_TASK_GRAPH_EXTENDED_V2.json')
    library_models=list(graph['models'])
    d123_scope=B16/'resources/DIMENSION123_EXTENSION_V1.json'
    if d123_scope.exists():
        d123_graph=B16/'resources/DIMENSION123_TASK_GRAPH_V1.json'
        expected.append(d123_graph)
        expected.append(B16/'resources/DIMENSION123_PREPARATION_V1.json')
        expected.append(B16/'resources/DIMENSION123_EARLY_FEEDBACK_SEMANTICS_V1.json')
        expected.append(B16/'resources/DIMENSION123_MONITOR_TIMING_NOTE_V1.json')
        expected.append(B16/'resources/progress_reviews/DIMENSION123_PHYSICAL_CONTROLS_V1.json')
        for slug in ['n21','n22','n23']:
            expected.append(B16/f'accepted/B16_NEW_{slug}_S20261027.json')
        if d123_graph.exists():library_models+=read(d123_graph)['models']
    for item in library_models:
        cfg=read(item['config']['path']);path=B16/'accepted'/(cfg['name']+'.json')
        expected.append(path)
        if not path.exists():continue
        kind=item['kind'];label={'A1_SHUFFLE':'跨会话打乱配对','A3_RANDOM_GROUP':'大小匹配随机分组','A4_RANDOM384':'独立全384维随机偏置'}.get(kind)
        if kind=='A2_DIMENSION':label='D'+str(item['dimension'])
        if kind=='A5_K':label='K'+str(item['K'])+'固定中心'
        assert label is not None
        if item.get('construction_seed'):label+='／构库'+str(item['construction_seed'])
        models.append(normalized(path,label,kind,dimension=item.get('dimension'),K=item['K'],
                                 construction_seed=item.get('construction_seed')))
    additions=B16/'stage2_new_controls_v1'
    random_graph=optional(additions/'resources/S213_TASK_GRAPH_V1.json')
    for item in (random_graph or {}).get('models',[]):
        cfg=read(item['config']['path']);path=B16/'accepted'/(cfg['name']+'.json');expected.append(path)
        if path.exists():
            models.append(normalized(path,'方向和幅度都随机／构库'+str(item['construction_seed']),
                'S213_FULL_RANDOM',K=32,dimension=384,construction_seed=item['construction_seed'],config=item['config']))
        native=additions/'S214_native_random'/('C'+str(item['construction_seed']))/'ACCEPTANCE.json'
        expected.append(native)
        if native.exists():
            row=normalized(native,'完全随机库＋官方Nav2／构库'+str(item['construction_seed']),
                'S214_NATIVE',K=32,dimension=384,construction_seed=item['construction_seed'])
            feedback=B16/'feedback/NEW'/item['variant']/'K32/merged/v1/L0/COMPLETE.json'
            row['Oracle']=oracle_rows(read(feedback)['rows']);models.append(row)
    enterprise=additions/'S216_targeted_build/ACCEPTANCE_V1.json'
    if enterprise.exists():
        cp=B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json';cfg=read(cp)
        row=normalized(enterprise,'真实配对＋企业合成配对构库','S216_LIBRARY',K=32,dimension=48,config=ref(cp))
        row.update(seed=cfg['seed'],dose=cfg['lambda_fixed'],training_metadata_from_bound_config=True)
        models.append(row)
    enterprise_decision=optional(additions/'S216_targeted_build/REPEAT_DECISION_V1.json')
    if enterprise_decision and enterprise_decision['status']=='OPEN_S216_TWO_DECLARED_TRAINING_REPEATS':
        expected.extend(additions/f'S216_targeted_build/{name}' for name in
                        ['REPEATS/SCIENTIFIC_REVIEWS_COMPLETE_V1.json','THREE_SEED_COMPARISON_V1.json'])
        for seed in enterprise_decision['seeds']:
            path=additions/f'S216_targeted_build/REPEATS/S{seed}/ACCEPTANCE_V1.json'
            expected.append(path)
            if not path.exists():continue
            cp=additions/f'S216_targeted_build/optional_repeats/configs/S{seed}.json';cfg=read(cp)
            row=normalized(path,f'真实＋企业合成构库／seed{seed}','S216_LIBRARY',K=32,dimension=48,config=ref(cp))
            row.update(seed=cfg['seed'],dose=cfg['lambda_fixed'],training_metadata_from_bound_config=True)
            models.append(row)
    extra_path=additions/'S217_score_aux/ACCEPTANCE_V1.json'
    if extra_path.exists():
        for row in read(extra_path)['rows']:
            by={r['population']:r for r in row['metrics']};test=by['TEST']
            models.append(dict(label='F额外监督／'+row['kind'],group='S217_EXTRA',receipt=ref(extra_path),
                metrics={p:float(by[p]['ePDMS']) for p in POPS},Oracle=main['Oracle'],seed=20261027,dose=1.,
                K=32,dimension=48,delta_main=test['delta_main'],CI=test['paired_main']['session_bootstrap_95'],extra_kind=row['kind'],
                config=ref(additions/'S217_score_aux/configs'/(row['kind']+'_v2.json'))))
    cfg=read(B16/'configs/NEW/A6_DIRECT.json');path=B16/'accepted'/(cfg['name']+'.json');expected.append(path)
    if path.exists():models.append(normalized(path,'无扩散的直接候选读出','A6_DIRECT',K=32,dimension=48))
    native=B16/'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json';expected.append(native)
    if native.exists():
        row=normalized(native,'实际轨迹＋官方Nav2四视角零适配','A7_OFFICIAL',K=32,dimension=48)
        row['Oracle']=main['Oracle'];models.append(row)
    repeats=optional(ROOT/'resources/S209_READY_REPEAT_CONFIGS_V1.json')
    repeat_labels={read(row['config']['path'])['name']:row['label'] for row in (repeats or {}).get('models',[])}
    cfgpaths=sorted((ROOT/'configs').glob('*.json'));seen=set()
    for cp in cfgpaths:
        cfg=read(cp);name=cfg.get('name')
        if name is None or name in seen:continue
        seen.add(name)
        path=ROOT/'accepted'/('S2_01_ACTUAL_FIXED_V1.json' if name=='B16_S2_01_ACTUAL_FIXED_S20261027' else name+'.json')
        if not path.exists():continue
        d=read(path)
        if 'population_metrics' not in d:continue
        group='OTHER';label=name;meta=dict(K=cfg['K'],dimension=48,config=ref(cp))
        if cfg.get('strong_global_K1'):
            match=re.search(r'W(256|512)',name);width=int(match.group(1));group='STRONG_K1'
            label=f'K1 MLP{width}／λ{cfg["lambda_fixed"]}／seed{cfg["seed"]}'
            meta['width']=width
        elif name.startswith('B16_S202_BASE'):
            group='BASE_SAMPLING';label=f'Base {cfg["K"]+1}采样＋匹配F／seed{cfg["seed"]}'
            meta['selection']='per_execution'
        elif name=='B16_S2_01_ACTUAL_NORMAL_S20261027':
            group='ACTUAL_NORMAL';label='修复实际轨迹＋匹配F／当前噪声重选';meta['selection']='per_execution'
        elif name=='B16_S2_01_ACTUAL_FIXED_S20261027':
            group='ACTUAL_FIXED';label='修复实际轨迹＋匹配F／固定S0选择'
        elif cfg.get('native_G_prefix3') or 'NATIVE_G_PREFIX3' in name:
            group='NATIVE_PREFIX3';label='原G前三步＋匹配F，执行原G5'
        elif name in repeat_labels:
            group='REPEAT';label=f'{REPEAT_LABELS.get(repeat_labels[name],repeat_labels[name])}／seed{cfg["seed"]}';meta['repeat_label']=repeat_labels[name]
        elif cfg.get('ablation_library'):
            library=read(cfg['ablation_library']['path']);variant=library.get('variant','')
            meta['library']=cfg['ablation_library']
            if variant.startswith('S205_'):
                group='RANDOM_D48';label='独立随机D48／'+variant.removeprefix('S205_RANDOM48_')
            elif variant.startswith('S207_'):
                match=re.search(r'P(25|50|75)_K(4|8|32)',variant);assert match
                group='DATA_K';meta['fraction']=int(match.group(1))/100;label=f'{match.group(1)}%配对／K{cfg["K"]}'
            elif variant.startswith('S204_'):
                group='GT_QUALITY';label='GT误差选择教师端点和配对'
        row=normalized(path,label,group,**meta)
        if group in ['ACTUAL_FIXED','NATIVE_PREFIX3'] or (group=='REPEAT' and cfg.get('auxiliary_not_used')):
            row['Oracle']=main['Oracle']
        if group=='ACTUAL_NORMAL':
            source=optional(ROOT/'resources/S201_CURRENT_NOISE_ORACLE_V1.json')
            if source:row['Oracle']=oracle_rows(source['rows'])
        if group=='BASE_SAMPLING':
            source=optional(ROOT/'resources/S202_SOURCE_ACCEPTANCE_V1.json')
            if source:row['Oracle']=oracle_rows(source['primary_Oracle_rows'])
        row['dose']=cfg.get('lambda_fixed',1.)
        models.append(row)
    directpath=ROOT/'accepted/S210_S211_A_DIRECT_V1.json'
    if directpath.exists():
        d=read(directpath)
        for index,label in [(0,'不修复，直接执行Base A3'),(1,'固定主方法选择，直接执行A3')]:
            row=dict(label=label,group='DIRECT_A_DRIVING',receipt=ref(directpath),metrics={},Oracle={},
                     seed=20261027,dose=1.,K=0 if index==0 else 32,CI=None)
            for p in POPS:
                value=d['populations'][p]['policies'][index];row['metrics'][p]=value['ePDMS']
                if p=='TEST':row.update(delta_main=value['delta_main'],CI=value['session_paired_main_95pct'],details=value)
            models.append(row)
    # The finite required outputs remain explicit even before dynamic fitting
    # has produced its downstream config list.
    expected += [B16/'resources/FINAL_REPORT_ACCEPTANCE_V7.json',
        ROOT/'resources/S202_SOURCE_ACCEPTANCE_V1.json',ROOT/'resources/S202_BUDGET_N_FROZEN_V1.json',
        ROOT/'resources/S201_CURRENT_NOISE_ORACLE_V1.json',ROOT/'analysis/S206_bootstrap/COMPLETE.json',
        ROOT/'resources/S201_S202_NORMAL_SOURCE_COMPARISON_V1.json',
        ROOT/'analysis/preview_material_diagnosis_v1/COMPLETE.json',
        ROOT/'analysis/strong_K1_physical_v2/COMPLETE.json',
        ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json',ROOT/'resources/S203_DOSE_SELECTION_V1.json',
        ROOT/'resources/S209_STRONG_K1_REPEAT_CONFIGS_V1.json',directpath]
    for index in range(12):
        cfg=read(ROOT/f'configs/static{index:02d}.json');expected.append(ROOT/'accepted'/(cfg['name']+'.json'))
    for manifest in ['S203_SIX_K1_WORKFLOW_INPUTS_V1.json','S209_READY_REPEAT_CONFIGS_V1.json','S209_STRONG_K1_REPEAT_CONFIGS_V1.json']:
        proof=optional(ROOT/'resources'/manifest)
        for row in (proof or {}).get('models',[]):
            cfg=read(row['config']['path']);expected.append(ROOT/'accepted'/(cfg['name']+'.json'))
    for seed in [20261026,20261027,20261028]:expected.append(ROOT/f'accepted/B16_S202_BASE33_S{seed}.json')
    for name in ['S201_NORMAL','S212_G_PREFIX3']:
        cfg=read(ROOT/f'configs/{name}.json');expected.append(ROOT/'accepted'/(cfg['name']+'.json'))
    # The GT-only config is created by the accepted pair reconstruction; its
    # task graph binds the library and fresh complete ordinary workflow.
    gt_configs=[p for p in cfgpaths if 'S204' in p.name or p.name=='GT_quality.json']
    assert gt_configs,'The declared GT-only workflow config must be present in the inventory.'
    for cp in gt_configs:
        cfg=read(cp);expected.append(ROOT/'accepted'/(cfg['name']+'.json'))
    transfer_roots=[ROOT/f'S208_transfers/S{seed}' for seed in [20261026,20261028]]
    transfer_roots.append(B16/'extra_RL_K32_transfer_v1')
    for root in transfer_roots:expected.append(root/'resources/TRANSFER_DELIVERY_ACCEPTANCE_V1.json')
    costnames=['S201_ACTUAL_FIXED','S201_ACTUAL_NORMAL','S202_BASE33','S210_A_BASE_v2','S211_A_SELECTED_v2','S212_G_PREFIX3','S203_K1_W256','S203_K1_W512']
    expected += [ROOT/f'deployment/{name}/ACCEPTANCE.json' for name in costnames]
    # The user's S2-13--17 extension is part of this same final report. Its
    # independent acceptance must exist before an older, narrower inventory
    # can declare the report ready. This is a delivery gate, never a compute
    # admission dependency.
    new_controls=B16/'stage2_new_controls_v1'
    if (new_controls/'EXECUTION_SCOPE_V1.json').exists():
        expected.append(new_controls/'resources/REPORT_SCOPE_ACCEPTANCE_V1.json')
        expected.extend(new_controls/f'{name}/REPEAT_DECISION_V1.json'
                        for name in ['S216_targeted_build','S217_score_aux'])
        if (new_controls/'S216_targeted_build/ANCESTRY_ACCOUNTING_V1.json').exists():
            expected.append(new_controls/'S216_targeted_build/ANCESTRY_ACCOUNTING_V1.json')
    s218=new_controls/'S218_v2_component_alignment'
    if (s218/'EXECUTION_SCOPE_V1.json').exists():
        expected.extend([s218/'labels_v2/merged/COMPLETE.json',s218/'PRIVILEGED_DIAGNOSTICS_V1.json',s218/'ACCEPTANCE_V1.json'])
    s218_repeat_decision=optional(s218/'REPEAT_DECISION_V1.json')
    if s218_repeat_decision:
        expected.extend(s218/f'REPEATS/S{seed}/ACCEPTANCE_V1.json' for seed in s218_repeat_decision['seeds'])
    expected=list(dict.fromkeys(map(Path,expected)));missing=[str(p) for p in expected if not p.exists()]
    extra=dict(scope=optional(new_controls/'EXECUTION_SCOPE_V1.json'),
        native_system=optional(new_controls/'S215_native_DrivoR_Nav2/ACCEPTANCE.json'),
        native_system_metrics=optional(new_controls/'S215_native_DrivoR_Nav2/summary/TEST/COMPLETE.json'),
        native_system_cost=optional(new_controls/'S215_native_DrivoR_Nav2/performance/ACCEPTANCE.json'),
        random_libraries=optional(new_controls/'resources/S213_LIBRARIES_V1.json'),
        random_full_workflows=optional(new_controls/'resources/S213_TASK_GRAPH_V1.json'),
        native_random_workflows=optional(new_controls/'resources/S214_TASK_GRAPH_V1.json'),
        native_random_recovery=optional(new_controls/'resources/S214_RECOVERY_PROTOCOL_IDENTITY_V2.json'),
        enterprise_audit=optional(new_controls/'S216_targeted_build/audit/formal/COMPLETE.json'),
        SimScale_audit=optional(new_controls/'S217_score_aux/audit/formal/COMPLETE.json'),
        enterprise_eligibility=optional(new_controls/'S216_targeted_build/ELIGIBILITY_V2.json'),
        SimScale_eligibility=optional(new_controls/'S217_score_aux/ELIGIBILITY_V2.json'),
        synthetic_generation_gate=optional(new_controls/'resources/SYNTHETIC_GENERATION_DSW_ACCEPTANCE_V1.json'),
        synthetic_metric_gate=optional(new_controls/'resources/SYNTHETIC_PRODUCTION_METRIC_DSW_ACCEPTANCE_V1.json'),
        synthetic_engineering_recovery=optional(new_controls/'resources/SYNTHETIC_PROGRESS_RECOVERY_TASK_GRAPH_V4.json'),
        synthetic_io_parity=optional(new_controls/'resources/cache_worker_recovery_v4/DSW_IO_SCORES_ACCEPTANCE_V4.json'),
        synthetic_io_actual=optional(new_controls/'resources/cache_worker_recovery_v4/DLC_IO_PROBE_ACCEPTANCE_V1.json'),
        S217_inputs=optional(new_controls/'S217_score_aux/inputs_v1/COMPLETE.json'),
        S217_acceptance=optional(new_controls/'S217_score_aux/ACCEPTANCE_V1.json'),
        S216_acceptance=optional(new_controls/'S216_targeted_build/ACCEPTANCE_V1.json'),
        S216_pairs=optional(new_controls/'S216_targeted_build/pairing_v1/FULL_ACCEPTANCE_V1.json'),
        S216_fit=optional(new_controls/'S216_targeted_build/library_fit_v1/COMPLETE.json'),
        S216_ancestry_accounting=optional(new_controls/'S216_targeted_build/ANCESTRY_ACCOUNTING_V1.json'),
        S216_oracle_coverage=optional(new_controls/'S216_targeted_build/ORACLE_COVERAGE_COMPARISON_V1.json'),
        S216_repeat_decision=enterprise_decision,
        S216_three_seed_comparison=optional(new_controls/'S216_targeted_build/THREE_SEED_COMPARISON_V1.json'),
        S217_repeat_decision=optional(new_controls/'S217_score_aux/REPEAT_DECISION_V1.json'),
        random_route_costs=[optional(new_controls/'random_raw_cost_v1'/name/'ACCEPTANCE.json')
            for name in ['S213_FIRST_RANDOM_LATENT','S214_FIRST_RANDOM_NATIVE']],
        S218_scope=optional(s218/'EXECUTION_SCOPE_V1.json'),
        S218_labels=optional(s218/'labels_v2/merged/COMPLETE.json'),
        S218_privileged=optional(s218/'PRIVILEGED_DIAGNOSTICS_V1.json'),
        S218_acceptance=optional(s218/'ACCEPTANCE_V1.json'),S218_repeat_decision=s218_repeat_decision,
        S218_repeats=[optional(s218/f'REPEATS/S{seed}/ACCEPTANCE_V1.json') for seed in (s218_repeat_decision or {}).get('seeds',[])])
    return dict(main=main,base=base,models=models,baseline=baseline,new_controls=extra,
        detailed_main_reproduction=read(X/'resources/DETAILED_REPORT_ACCEPTANCE_V6.json'),
        required_paths=[str(p) for p in expected],missing=missing,
        geometry=optional(ROOT/'analysis/S206_bootstrap/COMPLETE.json'),
        dimension_library_geometry=optional(ROOT/'analysis/DIMENSION_LIBRARY_GEOMETRY_V1.json'),
        K1_selection=optional(ROOT/'resources/S203_DOSE_SELECTION_V1.json'),
        S210_S211=optional(directpath),
        transfers=[dict(root=str(root),acceptance=optional(root/'resources/TRANSFER_DELIVERY_ACCEPTANCE_V1.json')) for root in transfer_roots],
        costs=[dict(name=name,acceptance=optional(ROOT/f'deployment/{name}/ACCEPTANCE.json')) for name in costnames])
