"""Independent mixed-domain full-policy audit and final standalone S6 report."""
from b13_common import *


def main():
    check_code();import numpy as np
    from b13_report import write,table,e
    from b13_report_extensions import mixed_sections
    from b13_finalize_reports import validate_html
    base=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1';source=base/'workflow/ACCEPTANCE.json';d=read(source)
    assert d['status']=='PASS_B13_EXPANDED_SYNTHETIC_RL_AND_REPAIR_WORKFLOW'
    meta=read(base/'DATA.json');feedback=read(base/'library/merged/COMPLETE.json');raw=np.load(feedback['components_path'],mmap_mode='r');checks=[]
    seen=read(ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json')
    assert len(meta['indices']['SYN_TRAIN'])==6522 and len(meta['indices']['TRAIN'])==85813
    assert feedback['teacher_count']==32768+6522
    values={p:[] for p in ['TRAIN','TUNE','TEST','SYN_TRAIN']}
    for model in d['models']:
        cfg=read(model['config']['path']);assert sha(model['config']['path'])==model['config']['sha256']
        assert cfg['real_and_synthetic_equal_scene_weights'] and cfg['auxiliary_training_population']==cfg['score_training_population']=='TRAIN_ALL'
        assert cfg['teacher_count']==39290 and cfg['no_CEM'] and cfg['base_family']=='MIXED_RL'
        root=Path(cfg['workflow_root']);run=root/'scorers'/cfg['name']/'formal'
        curves=[read(run/f'epoch{ep}/evaluation/TUNE/COMPLETE.json') for ep in range(5)]
        selected=max(curves,key=lambda r:(r['PDMS'],-r['epoch']))['epoch'];assert selected==model['selected_epoch']
        init=read(run/'INITIALIZATION.json');assert init['no_historical_learned_init'] and init['views']=='current front only'
        for ep in range(1,5):
            a=root/'runs'/cfg['name']/f'formal/epoch{ep}';epoch=read(a/'COMPLETE.json');ranks=[read(a/f'rank{rank:02d}_FINAL.json') for rank in range(16)]
            assert epoch['exposed']==39290 and epoch['calls']==3 and len({r['weights_sha256'] for r in ranks})==1
            assert any(r['gradient']>0 for r in epoch['trace'])
            trained=read(run/f'epoch{ep}/COMPLETE.json');assert trained['exposed']==92335 and any(r['gradient']>0 for r in trained['trace'])
        for pop in values:
            receipt=run/f'epoch{selected}/evaluation/{pop}/COMPLETE.json';r=read(receipt);z=np.load(r['result']['path']);ids=np.array(meta['indices'][pop]);assert np.array_equal(ids,z['indices'])
            choice=z['scores'].argmax(1);assert np.array_equal(choice,z['choice'])
            actual=np.array(raw[ids,choice,:,0])*100;baseline=np.array(raw[ids,0,:,0])*100
            assert abs(actual-z['selected_per_noise']).max()<1e-10 and abs(actual.mean()-r['PDMS'])<1e-10
            assert abs(actual.mean()-model['results'][pop]['PDMS'])<1e-10
            values[pop].append(float(actual.mean()));checks.append(dict(name=model['name'],population=pop,scenes=len(ids),PDMS=float(actual.mean()),Base=float(baseline.mean()),source=ref(receipt)))
    assert len(checks)==12
    for pop,observed in values.items():
        assert abs(np.mean(observed)-d['statistics'][pop]['mean'])<1e-10
        assert abs(np.std(observed,ddof=1)-d['statistics'][pop]['training_seed_SD'])<1e-10
    audit=base/'workflow/FINAL_NUMERIC_AUDIT.json';atomic(audit,dict(status='PASS_B13_MIXED_THREE_MODELS_12_POPULATIONS_INDEPENDENTLY_RECOMPUTED',time=stamp(),checks=checks,full_A_FH_training_exposure_verified=True,source=ref(source)),True)
    test=d['statistics']['TEST'];main=read(ROOT/'stage2_strength/MAIN_METHOD_SELECTION.json')
    sections=[('结论',f'<p>使用最终合成续训Base及真实＋实际曝光合成数据，完整重建配对、专家、三步辅助与单前视选择。三个独立模型TEST均值<b>{test["mean"]:.4f} PDMS</b>，相对该续训Base提高<b>{test["repair_gain"]:+.4f}</b>；训练seed标准差{test["training_seed_SD"]:.4f}。</p><p>这说明修复流程在改变后的Base和扩充数据上仍可产生增益，但没有超过纯真实、原RL核心流程的92.4074。两者同时改变Base、配对和训练人口，不能将差距单独解释为合成数据的正面或负面因果作用。合成4秒代理与真实官方PDMS始终分列。</p>')]+mixed_sections(table,e)+[('独立复核与训练来源','<details><summary>展开配置、逐人口数字和复核路径</summary>'+table(['模型','TRAIN','TUNE','TEST','SYN代理'],[[m['name'],*[f'{m["results"][p]["PDMS"]:.4f}' for p in values]] for m in d['models']])+'<p><code>'+e(source)+'</code></p><p><code>'+e(audit)+'</code></p><p>验证选模只用完整真实TUNE；TEST为历史反复观察的评价集，不声称新盲测。三个模型成绩平均，不是在线集成。</p></details>')]
    artifact=write('stage6_repair_after_synthetic_rl.html','合成RL后重建：扩充数据上的修复增益',sections,finalizing=True,notice='本阶段三训练种子、完整真实TRAIN／TUNE／TEST及独立合成代理评价均已完成；不改变原核心方法主结果。')
    validate_html(artifact['path']);registry=ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json';record=read(registry)
    record['finalized_files']['stage6_repair_after_synthetic_rl.html']=dict(artifact=artifact,source=ref(source),numeric_audit=ref(audit),code=ref(Path(__file__).resolve()))
    record.update(time=stamp());atomic(registry,record)
    atomic(base/'FINAL_DELIVERY.json',dict(status='PASS_B13_EXPANDED_REPAIR_REPORT_AND_INDEPENDENT_AUDIT',time=stamp(),report=artifact,audit=ref(audit),ordinary_acceptance=ref(source)),True)
    print('S6_FINAL_REPORT_ACCEPTED',artifact,flush=True)


if __name__=='__main__':main()
