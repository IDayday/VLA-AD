"""Final full-scope evidence, figure, HTML navigation and numeric audit."""
from pathlib import Path
from html.parser import HTMLParser
import base64
import hashlib
import json
from comprehensive_data_v1 import load,read,ref,ROOT,B16
from s201_actual_matching_v1 import save

class Document(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.anchors=[];self.images=[];self.fold_count=0;self.tables=0
    def handle_starttag(self,tag,attrs):
        row=dict(attrs)
        if row.get('id'):self.ids.append(row['id'])
        if tag=='a' and row.get('href','').startswith('#'):self.anchors.append(row['href'][1:])
        if tag=='img':self.images.append(row)
        if tag=='details':self.fold_count+=1
        if tag=='table':self.tables+=1

def main():
    data=load();assert not data['missing'],data['missing']
    reproduction=data['detailed_main_reproduction']
    assert reproduction['status']=='PASS_DETAILED_MAIN_REPRODUCTION_REPORT_V6'
    for key in ['report','method_spec','input_environment','bank_rebuild','raw_DSW']:
        assert ref(reproduction[key]['path'])==reproduction[key]
    d123=B16/'resources/DIMENSION123_PREPARATION_V1.json'
    if d123.exists():
        preparation=read(d123)
        assert preparation['dimensions']==[1,2,3] and len(preparation['models'])==3
        for item in preparation['source_files']+[preparation['DSW_smoke'],
                preparation['physical_controls'],preparation['task_graph'],preparation['source_baseline']]:
            assert ref(item['path'])==item
        for model in preparation['models']:
            for key in ['config','library']:assert ref(model[key]['path'])==model[key]
    build_path=ROOT/'resources/COMPREHENSIVE_BUILD_STRICT_V1.json';build=read(build_path)
    assert build['strict'] and not build['missing']
    assert ref(build['report']['path'])==build['report']
    for source in build['generator_sources']:assert ref(source['path'])==source
    for source in build.get('diagnostic_evidence',[]):assert ref(source['path'])==source
    subsets=ROOT/'analysis/DATA_SUBSET_LIBRARY_GEOMETRY_V1.json'
    if subsets.exists():
        geometry=read(subsets)
        assert geometry['no_trajectory_or_quality_labels_read'] and geometry['no_new_library_or_model_selected']
        assert ref(geometry['original_basis']['path'])==geometry['original_basis']
        for row in geometry['rows']:
            for key in ['library','physical_vectors']:assert ref(row[key]['path'])==row[key]
            assert row['percent'] in [25,50,75] and row['same_physical_RMS']
    within=ROOT/'analysis/DATA_SUBSET_WITHIN_K_V1.json'
    if within.exists():
        comparison=read(within)
        assert comparison['no_new_training_or_model_selection'] and comparison['common_full_D0_and_A_F_exposure_retained']
        assert len(comparison['rows'])==9 and comparison['bootstrap_draws']==5000
        for row in comparison['rows']:
            assert ref(row['model']['path'])==row['model'] and ref(row['full_model']['path'])==row['full_model']
            assert row['K'] in [4,8,32] and row['fraction'] in [.25,.5,.75]
            assert [v['population'] for v in row['populations']]==['TRAIN','TUNE','TEST']
            for metric in row['populations']:
                assert ref(metric['source']['path'])==metric['source'] and ref(metric['reference']['path'])==metric['reference']
                assert abs(metric['ordinary']-metric['full_same_K']-metric['delta'])<1e-9
            assert len(row['populations'][2]['session_paired95'])==2
    synthetic_coverage=B16/'stage2_new_controls_v1/S216_targeted_build/ORACLE_COVERAGE_COMPARISON_V1.json'
    if synthetic_coverage.exists():
        coverage=read(synthetic_coverage)
        assert coverage['same_K_33_including_Base'] and coverage['no_new_library_or_threshold_or_model_selected']
        assert coverage['conditional_coverage_not_joint_Oracle_or_ordinary_policy']
        for key in ['original_feedback','synthetic_feedback','original_conditional_arrays','new_conditional_arrays']:
            assert ref(coverage[key]['path'])==coverage[key]
        assert [row['population'] for row in coverage['rows']]==['TRAIN','TUNE','TEST']
        for row in coverage['rows']:
            for key in ['old_Oracle','new_Oracle']:assert ref(row[key]['path'])==row[key]
            candidate=row['conditional_fixed_Base_neighbours']
            assert candidate['old']['no_candidate_ge90']-candidate['new']['no_candidate_ge90']==candidate['newly_reach_ge90']-candidate['lose_ge90']
            assert sum(g['scenes'] for g in row['groups'])==row['scenes']
            oracle=row['joint_Oracle'];assert abs(oracle['new']-oracle['old']-oracle['delta'])<1e-9
            for kind in ['old','new']:assert 0<=candidate[kind]['mean_high_near_best_count']<=33
    evidence=read(build['normalized_evidence']['path'])
    assert not evidence['missing'] and evidence['main']['receipt']==data['main']['receipt']
    enterprise=data['new_controls'].get('S216_three_seed_comparison')
    ancestry=data['new_controls'].get('S216_ancestry_accounting')
    if ancestry:
        assert ancestry['unique_source_combinations_not_independent_statistical_samples']
        assert ancestry['same_A_B_qualified_variant_weights_sum_one']
        assert ancestry['qualified_pairs']==dict(rows=203,distinct_A=91,distinct_B=147,distinct_A_B_combinations=185)
        assert abs(ancestry['synthetic_fit_weight_fraction']-185/(2386+185))<1e-12
        for source in ancestry['sources']:assert ref(source['path'])==source
    if enterprise:
        import numpy as np
        new=[m for m in data['models'] if m['group']=='S216_LIBRARY']
        assert len(new)==3 and sorted(m['seed'] for m in new)==[20261026,20261027,20261028]
        old=read(enterprise['baseline_three_seed_evidence']['path'])
        assert ref(enterprise['baseline_three_seed_evidence']['path'])==enterprise['baseline_three_seed_evidence']
        old=next(g for g in old['groups'] if g['K']==32 and g['dose']==1.)
        assert len(enterprise['per_seed'])==9 and len(old['models'])==3
        assert enterprise['all_declared_seeds_retained'] and enterprise['session_intervals_do_not_include_training_seed_uncertainty']
        for row in enterprise['rows']:
            pop=row['population'];a=[m['metrics'][pop] for m in new]
            b=[next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population']==pop) for m in old['models']]
            assert abs(float(np.mean(a))-row['mixed_library_mean'])<1e-9
            assert abs(float(np.std(a,ddof=1))-row['mixed_library_sample_std'])<1e-9
            assert abs(float(np.mean(b))-row['real_only_mean'])<1e-9
            assert abs(row['mixed_library_mean']-row['real_only_mean']-row['mean_paired_delta'])<1e-9
            for source in row['source']:
                for key in ['mixed_acceptance','new','old']:assert ref(source[key]['path'])==source[key]
    assert ref(build['quality_groups']['path'])==build['quality_groups']
    groups=read(build['quality_groups']['path'])
    assert groups['all_group_contributions_reproduce_population_delta']
    assert len(groups['rows'])==3*(1+len(data['models']))
    for row in groups['rows']:
        assert sum(group['scenes'] for group in row['groups'])==row['scenes']
        assert abs(sum(group['population_contribution'] for group in row['groups'])-row['delta_Base'])<1e-9
    assert ref(build['training_cost']['path'])==build['training_cost']
    costs=read(build['training_cost']['path'])
    assert costs['allocated_GPU_hours_not_measured_GPU_utilization']
    for row in costs['rows']:
        for task in row['tasks']:
            for key in ['task','started','result']:assert ref(task[key]['path'])==task[key]
            assert task['allocated_GPUs']==16 and task['wall_seconds']>=0
    assert ref(build['transfer_summary']['path'])==build['transfer_summary']
    transfer=read(build['transfer_summary']['path'])
    assert transfer['all_means_checked_against_accepted_raw_arrays'] and len(transfer['records'])==12
    for row in transfer['records']:
        for key in ['source','arrays']:assert ref(row[key]['path'])==row[key]
        assert len(row['per_noise'])==5 and abs(sum(row['per_noise'])/5-row['selected'])<1e-9
        assert abs(row['selected']-row['Base']-row['delta'])<1e-9
    visual_path=ROOT/'resources/COMPREHENSIVE_FIGURES_VISUAL_REVIEW_V1.json';visual=read(visual_path)
    assert visual['status']=='PASS_COMPREHENSIVE_FINAL_FIGURES_ACTUAL_VISUAL_REVIEW'
    assert visual['build']==ref(build_path) and visual['all_figures_actually_viewed']
    expected_figures=[row['evidence'] for row in build['figures']]
    assert visual['figures']==expected_figures
    for row in expected_figures:assert ref(row['path'])==row
    text=Path(build['report']['path']).read_text();doc=Document();doc.feed(text)
    assert len(doc.ids)==len(set(doc.ids)) and set(doc.anchors)<=set(doc.ids)
    assert set(doc.ids)>={'baseline','pairs','space','capacity','selection','repeat','cost','scope'}
    assert len(doc.images)==len(build['figures'])>=5 and doc.fold_count>=12 and doc.tables>=20
    assert 'position:fixed' in text and '<nav>' in text and '下载' not in text
    hashes=[]
    for row in doc.images:
        assert row.get('alt') and row['src'].startswith('data:image/png;base64,')
        hashes.append(hashlib.sha256(base64.b64decode(row['src'].split(',',1)[1])).hexdigest())
    from collections import Counter
    assert Counter(hashes)==Counter(row['sha256'] for row in expected_figures)
    assert Counter((digest,row['alt']) for digest,row in zip(hashes,doc.images))==Counter((r['evidence']['sha256'],r['title']) for r in build['figures'])
    for model in data['models']:
        assert ref(model['receipt']['path'])==model['receipt']
        assert read(model['receipt']['path'])['status'].startswith('PASS')
        for population in ['TRAIN','TUNE','TEST']:
            assert f'{model["metrics"][population]:.4f}' in text,(model['label'],population)
        for value in model['Oracle'].values():
            if value is not None:assert f'{value:.4f}' in text,(model['label'],'Oracle',value)
    statuses=[]
    for name in data['required_paths']:
        record=read(name);assert isinstance(record.get('status'),str) and record['status']
        statuses.append(dict(path=name,status=record['status'],receipt=ref(name)))
    for name,digest in build['stage1_four_reports_unchanged'].items():
        assert ref(name)['sha256']==digest
    save(ROOT/'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json',dict(
        status='PASS_B16_TWO_STAGE_COMPLETE_COMPREHENSIVE_DELIVERY',
        report=build['report'],build=ref(build_path),visual_review=ref(visual_path),validation_code=ref(__file__),
        normalized_evidence=build['normalized_evidence'],ordinary_rows=len(data['models']),
        quality_groups=build['quality_groups'],training_cost=build['training_cost'],transfer_summary=build['transfer_summary'],
        all_required_outputs=len(statuses),required_scientific_outputs=statuses,
        report_all_sources_and_core_numbers_verified=True,
        figures_embedded_hash_exact=True,left_fixed_TOC_and_anchors_checked=True,
        tables=doc.tables,folds=doc.fold_count,
        stage1_supporting_reports_unchanged=build['stage1_four_reports_unchanged'],
        no_goal_completion_until_this_gate_and_user_scope_rechecked=True,
        no_nodes_or_workers_released=True))
    print('FULL_BATCH16_COMPREHENSIVE_REPORT_INDEPENDENTLY_ACCEPTED',build['report']['path'],flush=True)

if __name__=='__main__':main()
