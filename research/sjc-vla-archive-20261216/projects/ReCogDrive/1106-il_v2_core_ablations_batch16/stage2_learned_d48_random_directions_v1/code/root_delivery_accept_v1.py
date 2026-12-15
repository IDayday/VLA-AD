"""Root independent numerical/selection/library/report audit; no simulation or GPU work."""
from pathlib import Path
import json,hashlib,re,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent;POOL=Path('/mnt/workspace/compute-pool/pools/main')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def main():
    final=ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V2.json'
    if not final.exists():print('WAIT_S255_FINAL_V2_NOT_YET_AVAILABLE',flush=True);return
    done=read(final);assert done['status']=='PASS_B16_S255_NUMERICS_COSTS_REPORT_AND_PREVIOUS_CONTENT'
    assert done['all_TRAIN_TUNE_TEST_complete'] and done['all_required_TUNE_checkpoints'] and done['all_three_banks_retained']
    assert sha(done['analysis']['path'])==done['analysis']['sha256'] and sha(done['report']['path'])==done['report']['sha256']
    data=read(done['analysis']['path']);graph=read(ROOT/'resources/TASK_GRAPH_V1.json');models={m['construction_seed']:m for m in graph['models']}
    assert set(models)=={2026111601,2026111602,2026111603};rows=[]
    for row in data['models']:
        seed=row['construction_seed'];m=models[seed];cfg=read(m['config']);lib=read(m['library']);assert cfg['seed']==row['training_seed']==lib['training_seed']==20261027
        assert lib['construction_seed']==seed and lib['K']==32 and lib['dimension']==48 and lib['dose']==1
        assert lib['no_original_coordinates_angles_labels_or_scores_used_by_generator'] and lib['no_feedback_guided_rejection_or_sign_flip'] and lib['retains_GT_only_through_learned_D48']
        assert sha(lib['artifact']['path'])==lib['artifact']['sha256'];z=np.load(lib['artifact']['path']);basis=z['basis'];delta=z['delta'];raw=np.random.default_rng(seed).standard_normal((32,48))
        assert np.array_equal(raw,z['random_coordinates']) and basis.shape==(384,48) and delta.shape==(33,384) and not delta[0].any()
        assert np.max(abs(basis.T@basis-np.eye(48)))<1e-10
        mapped=raw@basis.T;direction=mapped/np.linalg.norm(mapped,axis=1,keepdims=True)
        physical=direction*(np.asarray(lib['source_physical_RMS'])[:,None]*np.sqrt(384))
        assert np.max(abs(physical-delta[1:]))<1e-6 and np.max(abs(delta[1:]-(delta[1:]@basis)@basis.T))<1e-6
        assert np.max(abs(np.sqrt(np.square(delta[1:].astype(np.float64)).mean(1))-lib['source_physical_RMS']))<1e-7
        run=Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal';selection=read(run/'SELECTION.json');course=read(run/'COMPLETE.json')
        assert not selection['uses_TEST'] and course['main_epoch']==selection['epoch']==row['selected_F_epoch']
        assert course['original_IL_G_frozen'] and course['no_historical_learned_init'] and not course['engineering_only']
        curve=[read(run/f'epoch{e}/evaluation/TUNE/COMPLETE.json')['ePDMS'] for e in range(5)]
        assert selection['epoch']==max(range(5),key=lambda e:(curve[e],-e))
        checked={}
        for pop,n in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
            source=run/f"epoch{selection['epoch']}/evaluation/{pop}/COMPLETE.json";d=read(source);assert d['scenes']==n and d['ordinary'] and d['single_front'] and d['exact_selected_policy_EC'] and d['choice_fixed_for_S0_S4']
            assert sha(d['result']['path'])==d['result']['sha256'];a=np.load(d['result']['path']);values=a['selected_per_noise'];base=a['Base_per_noise']
            assert values.shape==base.shape==(n,5) and a['scores'].shape==(n,33) and np.isfinite(values).all() and np.isfinite(a['scores']).all()
            assert np.array_equal(np.argmax(a['scores'],axis=1),a['choice']) and len(set(a['indices'].tolist()))==n
            assert abs(float(values.mean())-d['ePDMS'])<1e-9 and abs(float(values.mean())-row['metrics'][pop]['ePDMS'])<1e-9
            assert abs(float(base.mean())-d['Base_ePDMS'])<1e-9 and np.allclose(values.mean(0),d['per_noise_ePDMS'],atol=1e-9,rtol=0)
            assert row['metrics'][pop]['Oracle']['Oracle_ePDMS']+1e-8>=float(values.mean())
            assert abs((float(values.mean())-data['main_population_metrics'][pop]['ePDMS'])-row['metrics'][pop]['delta_main'])<1e-9
            checked[pop]=dict(scenes=n,ePDMS=float(values.mean()),delta_Base=float((values-base).mean()),source=ref(source))
        assert len(row['training_costs'])==2 and all(len(c['rank_cost_records'])==16 for c in row['training_costs'])
        assert [c['updates_full_course'] for c in row['training_costs']]==[4096,5364]
        rows.append(dict(construction_seed=seed,training_seed=20261027,selected_epoch=selection['epoch'],metrics=checked))
    assert len(rows)==3
    tests=np.array([r['metrics']['TEST']['ePDMS'] for r in rows]);assert abs(tests.mean()-data['TEST_construction_mean'])<1e-9 and abs(tests.std(ddof=1)-data['TEST_construction_sample_SD'])<1e-9
    worst=min(rows,key=lambda r:(r['metrics']['TEST']['ePDMS'],r['construction_seed']));assert worst['construction_seed']==data['worst_display_seed']
    for cost in data['costs']:
        task=cost['task'];start=read(POOL/'claims'/task/'STARTED.json');end=read(POOL/'results'/(task+'.json'));assert end['status']=='COMPLETE'
        hours=(datetime.datetime.fromisoformat(end['time'])-datetime.datetime.fromisoformat(start['time'])).total_seconds()*len(start['allocation']['devices'])/3600
        assert abs(hours-cost['allocated_GPU_hours'])<1e-9
    report=Path(done['report']['path']);before=Path(done['before_final_report']['path']);s=report.read_text()
    pattern=r'<!-- B16_S25[45] BEGIN -->.*?<!-- B16_S25[45] END -->'
    assert re.sub(pattern,'',s,flags=re.S)==re.sub(pattern,'',before.read_text(),flags=re.S),'unowned_report_changed'
    section=re.search(r'<!-- B16_S255 BEGIN -->(.*?)<!-- B16_S255 END -->',s,re.S).group(1)
    for r in rows:
        assert str(r['construction_seed']) in section
        for pop in ['TRAIN','TUNE','TEST']:assert f"{r['metrics'][pop]['ePDMS']:.4f}" in section
    for text in ['构库随机性','最低','CPU预留']:assert text in section
    out=ROOT/'acceptance/ROOT_DELIVERY_ACCEPTANCE_V1.json';assert not out.exists()
    out.write_text(json.dumps(dict(status='PASS_ROOT_S255_COMPLETE_NUMERICS_SELECTION_CONSTRUCTION_COSTS_AND_REPORT',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        models=rows,construction_mean=float(tests.mean()),construction_sample_SD=float(tests.std(ddof=1)),worst_display_seed=worst['construction_seed'],
        all_three_banks_not_only_worst_retained=True,random_PC64_draws_and_RMS_recomputed=True,all_ordinary_S0_choices_recomputed_from_predictions=True,
        all_TRAIN_TUNE_TEST_means_recomputed=True,TUNE_only_selection_recomputed=True,allocated_GPU_hours_recomputed=True,
        outside_owned_report_sections_byte_identical=True,source=ref(final),report=ref(report),not_three_training_repeats=True),ensure_ascii=False,indent=2)+'\n')
    print('ROOT_S255_COMPLETE_DELIVERY_ACCEPTED',tests.tolist(),flush=True)

if __name__=='__main__':main()
