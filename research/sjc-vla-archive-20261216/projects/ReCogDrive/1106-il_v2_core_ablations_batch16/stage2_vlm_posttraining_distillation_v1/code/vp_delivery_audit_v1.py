"""Independent all20 staged-report QA and explicitly gated promotion.

Read accepted arrays/metadata only. No model forward, scheduler mutation or
node control. Large preaccepted weights/caches are not rehashed for layout QA.
"""
from vp_common_v2 import *
from html.parser import HTMLParser
from collections import Counter
from urllib.parse import urlsplit, unquote
import argparse, base64, math

TARGET = W/'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'


class Document(HTMLParser):
    def __init__(self):
        super().__init__()
        self.starts, self.ends = Counter(), Counter()
        self.ids, self.links, self.images, self.text, self.rows = [], [], [], [], []
        self.row, self.cell = None, None

    def handle_starttag(self, tag, attrs):
        self.starts[tag] += 1
        attrs = dict(attrs)
        if 'id' in attrs:self.ids.append(attrs['id'])
        if tag == 'a':
            assert 'download' not in attrs
            self.links.append(attrs.get('href', ''))
        if tag == 'img':self.images.append(attrs['src'])
        if tag == 'tr':self.row = []
        if tag in ('td', 'th'):self.cell = []

    def handle_endtag(self, tag):
        self.ends[tag] += 1
        if tag in ('td', 'th'):
            if self.row is not None and self.cell is not None:self.row.append(''.join(self.cell).strip())
            self.cell = None
        if tag == 'tr':
            if self.row is not None:self.rows.append(self.row)
            self.row = None

    def handle_data(self, value):
        self.text.append(value)
        if self.cell is not None:self.cell.append(value)


def close(a, b, tol=1e-9):
    assert math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-11), (a, b)


def save_parent(path, data):
    path = Path(path)
    assert path.resolve().is_relative_to(B16.resolve()) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.link(tmp, path)
    tmp.unlink()


def main(promote=False):
    import numpy as np
    receipt = ROOT/'acceptance/REPORT_STAGED_V16.json'
    staged = read(receipt)
    assert staged['status'] == 'STAGED_COMPLETE_VLM_REPORT_FOR_INDEPENDENT_QA' and staged['model_count'] == 20
    report = Path(staged['report']['path'])
    assert ref(report) == staged['report'] and sha(staged['figure']['path']) == staged['figure']['sha256']
    prior = staged['prior']
    archive = ROOT/'source_audit/prior_accepted_report/ablation_comprehensive.html'
    assert sha(archive) == prior['sha256']
    document, old = Document(), Document()
    document.feed(report.read_text())
    old.feed(archive.read_text())
    assert len(document.ids) == len(set(document.ids)) and 'vlm-posttraining' in document.ids
    assert set(old.ids).issubset(document.ids)
    for tag in ('main', 'section', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'details', 'figure'):
        assert document.starts[tag] == document.ends[tag], (tag, document.starts[tag], document.ends[tag])
    assert document.starts['script'] == old.starts['script'] == 0
    assert document.starts['nav'] == old.starts['nav'] == 1
    assert document.starts['table'] > old.starts['table'] and document.starts['details'] > old.starts['details']
    assert all(link[1:] in document.ids for link in document.links if link.startswith('#'))
    for link in document.links:
        if not link or link.startswith('#'):continue
        parsed = urlsplit(link)
        if parsed.scheme in ('http', 'https'):
            assert parsed.netloc
            continue
        assert not parsed.scheme, link
        assert (TARGET.parent/unquote(parsed.path)).resolve().exists(), link
    fresh_image = 'data:image/png;base64,'+base64.b64encode(Path(staged['figure']['path']).read_bytes()).decode()
    assert Counter(document.images) == Counter(old.images)+Counter([fresh_image])
    for image in document.images:
        assert image.startswith('data:image/png;base64,')
        assert base64.b64decode(image.split(',',1)[1], validate=True).startswith(b'\x89PNG\r\n\x1a\n')
    text = ''.join(document.text)
    for phrase in ('不是实测算力利用率', '完整TUNE', '非科研', '原JPEG', '原文件和全部分数不改写'):
        assert phrase in text, phrase
    counts = {'TRAIN':85813, 'TUNE':17475, 'TEST':12146}
    meta = read(NV/'resources/DATA.json')
    baseline = {}
    for pop in counts:
        p=W/f'1106-il_v2_k32_cross_benchmark_evaluation/workflow/scorers/K32_MAIN_L1_S20261027_R2/formal/epoch4/evaluation/{pop}/COMPLETE.json'
        ev = read(p)
        with np.load(ev['result']['path']) as z:
            assert np.array_equal(z['indices'], np.asarray(meta['indices'][pop]))
            baseline[pop] = z['Base_per_noise'].copy()
        assert baseline[pop].shape == (counts[pop],5)
    cost = read(ROOT/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json')
    assert cost['model_count']==20 and cost['status']=='PASS_PER_RECIPE_TRAINING_AND_SHARED_WORKFLOW_COSTS'
    costby={r['experiment']:r for r in cost['rows']}
    coverage=read(ROOT/'analysis/VLM_SAMPLING_COVERAGE_V2.json')
    covered={r['experiment']:r for r in coverage['rows']}
    deployment=read(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json')
    assert deployment['status']=='PASS_VLM_SELECTED_ORIGINAL_IMAGE_DEPLOYMENT_AND_REUSE'
    performance={r['experiment']:r for r in deployment['rows']}
    experiments={f'S{i}' for i in range(226,246)}
    assert set(costby)==set(covered)==set(performance)==experiments
    assert read(ROOT/'acceptance/TEST_SELECTION_METADATA_AUDIT_V1.json')['count']==20
    assert read(ROOT/'acceptance/TEACHER_DIAGNOSTICS_IDENTITY_V1.json')['count']==24
    checked, skipped_large = {}, set()

    def refs(value):
        if isinstance(value,dict):
            if {'path','sha256'} <= value.keys():
                path=Path(value['path']);assert path.is_file(), path
                if path.stat().st_size <= 128*2**20:
                    if str(path) not in checked:checked[str(path)]=sha(path)
                    assert checked[str(path)]==value['sha256'], path
                else:skipped_large.add(str(path))
            for child in value.values():refs(child)
        elif isinstance(value,list):
            for child in value:refs(child)

    results=[]
    for exp in sorted(experiments):
        fullpath=ROOT/'acceptance'/f'{exp}_FULL_V1.json';full=read(fullpath)
        assert full['status']=='PASS_VLM_POSTTRAINING_FULL_SELECTED_MODEL'
        cfg=read(ROOT/'configs'/f'{exp}.json')
        selection=read(ROOT/'selection'/exp/'BEST_TUNE.json')
        assert selection['status']=='COMPLETE_TUNE_SELECTED'
        assert selection['best']==max(selection['rows'],key=lambda r:(r['ePDMS'],-r['segment']))
        selected=selection['best']['segment'];chosenpath=ROOT/f'runs/{exp}/formal/segment{selected:02d}/COMPLETE.json'
        quality=read(ROOT/'analysis'/f'{exp}_QUALITY_V2.json');assert quality['status']=='PASS_VLM_QUALITY_COMPONENT_AND_MATCHED_CONTROL_COMPARISONS'
        poprows={q['population']:q for q in quality['rows']};values={}
        for pop,n in counts.items():
            src=read(full['populations'][pop]['source']['path'])
            assert src['scenes']==n and src['source_model']==ref(chosenpath)
            array=np.load(src['result']['path'],mmap_mode='r')
            assert array.shape==(n,5) and np.isfinite(array).all() and array.min()>=0 and array.max()<=100+1e-8
            close(array.mean(),full['populations'][pop]['ePDMS'])
            values[pop]=float(array.mean())
            q=poprows[pop];delta=(array-baseline[pop]).mean(1)
            close(delta.mean(),q['against_IL']['mean'])
            base=baseline[pop].mean(1)
            for group,take in zip(q['groups'],(base<70,(base>=70)&(base<=90),base>90)):
                assert group['scenes']==int(take.sum())
                close(delta[take].mean(),group['mean_change'])
                close(delta[take].sum()/n,group['contribution'])
            close(sum(g['contribution'] for g in q['groups']),delta.mean())
            if cfg['expert_teacher_only']:
                teacher=q['actual_fixed_teacher'];assert teacher['joint_policy_teacher_not_per_case_independent_max']
                close(delta.mean()/(teacher['ePDMS']-baseline[pop].mean()),teacher['student_gain_absorption'])
        matrix=[r for r in document.rows if len(r)==11 and r[0]==exp and r[5]==f'{values["TRAIN"]:.4f}' and r[6]==f'{values["TUNE"]:.4f}' and r[7]==f'{values["TEST"]:.4f}']
        assert len(matrix)==1,(exp,'missing or duplicate result matrix row')
        cr=costby[exp];assert cr['selected_segment']==selected
        for field,segments in [('completed_course',cr['segments']),('selected_training_prefix',[s for s in cr['segments'] if s['segment']<=selected])]:
            row=cr[field]
            close(sum(s['task']['seconds']*s['task']['allocated_GPUs']/3600 for s in segments),row['allocated_GPU_hours'])
            close(sum(s['task']['seconds']*s['task']['reserved_CPUs']/3600 for s in segments),row['reserved_CPU_hours'])
            assert sum(s['successful_updates'] for s in segments)==row['successful_optimizer_updates']
            assert sum(s['exposure'] for s in segments)==row['exposures']
            for segment in segments:
                part=read(segment['training_source']['path']);assert part['world']==16 and len(part['rank_statistics'])==16
                assert sum(x['exposure']['total'] for x in part['rank_statistics'])==segment['exposure']
                assert all(x['actual_updates']==part['steps'] for x in part['rank_statistics'])
        assert cr['completed_course']['exposures']==covered[exp]['completed_course']['exposures']
        assert cr['selected_training_prefix']['exposures']==covered[exp]['selected_weight_history']['exposures']
        cc,sc=cr['completed_course'],cr['selected_training_prefix']
        assert any(len(r)==13 and r[0]==exp and r[4]==str(sc['successful_optimizer_updates']) and r[5]==str(cc['successful_optimizer_updates']) and r[8]==f'{sc["allocated_GPU_hours"]:.3f}' and r[9]==f'{cc["allocated_GPU_hours"]:.3f}' for r in document.rows),(exp,'cost table')
        perf=performance[exp];measured=perf['measured_experiment'];mc=read(ROOT/'configs'/f'{measured}.json')
        assert mc['family']==cfg['family'] and mc['language_scope']==cfg['language_scope'] and mc['joint_head']==cfg['joint_head']
        d=read(perf['source']['path']);ms=read(ROOT/'selection'/measured/'BEST_TUNE.json')['best']['segment']
        assert d['source']==ref(ROOT/f'runs/{measured}/formal/segment{ms:02d}/COMPLETE.json')
        assert d['scenes']==128 and d['requests']==640 and d['repetitions']==5
        assert d['original_JPEG_decode_every_request'] and d['no_cached_features_or_trajectories_as_input']
        assert len(d['validation'])==128 and all(len(v['per_noise_errors'])==5 and max(v['per_noise_errors'])==0 for v in d['validation'])
        if cfg['language_scope']=='FULL':assert d['obsolete_training_master_references_removed']
        timing=read(d['timings']['path'])['records'];assert len(timing)==640
        assert len({(t['index'],t['repetition']) for t in timing})==640
        assert all(len([t for t in timing if t['repetition']==rep])==128 for rep in range(5))
        durations=np.asarray([t['end_to_end_ms'] for t in timing]);assert np.isfinite(durations).all() and (durations>0).all()
        close(np.median(durations),perf['P50_ms']);close(np.quantile(durations,.95),perf['P95_ms'])
        assert 'PPU-ZW810E' in d['hardware']['device']
        refs(full);refs(selection);refs(quality);refs(perf)
        results.append(dict(experiment=exp,selected_segment=selected,**values,measured_deployment_experiment=measured,source=ref(fullpath)))
    native=read(ROOT/'analysis/NATIVE_PER_RECIPE_COSTS_V1.json')
    scope=read(ROOT/'analysis/NATIVE_COST_COMPLETE_SCOPE_V1.json')
    native_total=sum(x['complete_selection_course']['allocated_GPU_hours'] for x in native['models'])
    native_training=next(x for x in scope['rows'] if x['category']=='accepted_lineage_parameter_training')
    close(native_total,native_training['allocated_GPU_hours']);assert native_training['tasks']==72 and len(native['models'])==8
    qa_path=ROOT/'acceptance/REPORT_NUMERIC_SOURCE_LINKS_QA_V1.json'
    qa=dict(status='PASS_ALL20_REPORT_NUMERIC_SOURCE_COST_DEPLOYMENT_AND_LINK_QA',time=stamp(),report=staged['report'],figure=staged['figure'],rows=results,
        tables=document.starts['table'],details=document.starts['details'],figures=document.starts['figure'],verified_small_source_files=len(checked),preaccepted_large_files_checked_for_existence=len(skipped_large),
        no_new_model_inference_or_TEST_selection=True,no_source_or_queue_mutations=True,publication_review_still_required=not promote)
    if qa_path.exists():assert read(qa_path)['report']==staged['report']
    else:save(qa_path,qa)
    if not promote:
        print('VLM_ALL20_REPORT_QA_PASS_VISUAL_AND_QUEUE_REVIEW_REQUIRED',str(qa_path),flush=True)
        return
    visualpath=ROOT/'analysis/REPORT_VISUAL_REVIEW_V1.json';visual=read(visualpath)
    assert visual['status']=='PASS_REPORT_VISUAL_LAYOUT_REVIEW' and visual['report']==staged['report'] and visual['figure']==staged['figure']
    queuepath=ROOT/'acceptance/FINAL_QUEUE_SCOPE_REVIEW_V1.json';queue=read(queuepath)
    assert queue['status']=='PASS_REQUIRED_BATCH16_QUEUE_WORK_CLOSED' and queue['no_required_pending_or_running_tasks']
    assert read(ROOT/'acceptance/CONDITIONAL_SCOPE_REVIEW_V1.json')['status']=='PASS_VLM_CONDITIONAL_SCOPE_REVIEW'
    assert read(ROOT/'analysis/REPORT_INTERPRETATION_V1.json')['based_on_all_18_and_conditions']
    assert TARGET.resolve()==Path(prior['path']).resolve()
    assert sha(TARGET)==prior['sha256'],'Formal report changed after archive; do not overwrite.'
    tmp=TARGET.with_name(TARGET.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_bytes(report.read_bytes())
    assert sha(TARGET)==prior['sha256']
    os.replace(tmp,TARGET)
    assert ref(TARGET)['sha256']==staged['report']['sha256']
    delivery=B16/'resources/BATCH16_FINAL_DELIVERY_V3.json'
    save_parent(delivery,dict(status='PASS_BATCH16_EXPANDED_UPSTREAM_POSTTRAINING_DISTILLATION_REPORT',time=stamp(),report=ref(TARGET),
        all20_models=results,QA=ref(qa_path),visual_review=ref(visualpath),queue_review=ref(queuepath),previous_report_archived=ref(archive),
        costs=ref(ROOT/'analysis/VLM_PER_RECIPE_COST_COMPARISON_V2.json'),deployment=ref(ROOT/'acceptance/VLM_DEPLOYMENT_V3.json'),
        original_scientific_results_preserved=True,public_nodes_workers_queue_retained=True,batch19_may_continue=True))
    save(ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json',dict(status='PASS_ALL_TWENTY_VLM_MODELS_AND_FORMAL_REPORT',models=20,legacy_filename_only=True,
        delivery=ref(delivery),report=ref(TARGET),time=stamp(),all_required_work_complete=True,public_nodes_workers_retained=True))
    print('VLM_ALL20_FORMAL_REPORT_DELIVERED',str(TARGET),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--promote-after-visual-and-queue-review',action='store_true')
    main(parser.parse_args().promote_after_visual_and_queue_review)
