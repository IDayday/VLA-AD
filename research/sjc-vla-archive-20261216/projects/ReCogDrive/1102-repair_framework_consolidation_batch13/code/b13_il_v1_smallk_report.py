"""Merge accepted K9/K10 into the original IL/PDMS report, preserving history.

This is a document/statistics step only. It never submits compute, changes a
model, alters a scientific acceptance, or overwrites the old recovery ledger.
"""
from b13_common import *
from b13_report import write, table, e
from b13_finalize_reports import f, signed, detail, bounds, validate_html
import argparse

BASE=ROOT/'stage4_il_v1_clean'
EXT=BASE/'extension_K9_K10_v1'
DEST=EXT/'report_merge_v1'
NAME='stage4b_il_pdms_transfer.html'


def main_rows(model):
    return {row['population']:row for row in model['rows'] if row['main']}


def load():
    accepted=read(EXT/'ACCEPTANCE.json')
    selected=read(EXT/'EXPANDED_MAIN_SELECTION.json')
    assert accepted['status']=='PASS_B13_IL_V1_K9_K10_FULL_THREE_SEED_EXTENSION'
    assert selected['status']=='FROZEN_B13_IL_V1_EXPANDED_K_BY_REPEATED_TUNE'
    assert not selected['uses_TEST'] and len(selected['models'])==23
    assert [g['K'] for g in selected['groups']]==[8,9,10,16,32]
    assert len(accepted['models'])==10
    for model in selected['models']:
        assert sha(model['config']['path'])==model['config']['sha256']
        rows=main_rows(model)
        assert set(rows)=={'TRAIN','TUNE','TEST'}
        for row in rows.values():
            assert sha(row['source']['path'])==row['source']['sha256']
    return selected


def statistics(selected):
    import numpy as np
    out=DEST/'SESSION_STATISTICS.json'
    if out.exists():
        result=read(out)
        assert result['source']==ref(EXT/'EXPANDED_MAIN_SELECTION.json')
        return result
    meta=read(BASE/'DATA.json');ids=np.array(meta['indices']['TEST'])
    sessions=np.array([meta['rows'][int(i)]['session'] for i in ids])
    names,assignment=np.unique(sessions,return_inverse=True);counts=np.bincount(assignment)
    draws=np.random.default_rng(20261105).integers(0,len(names),size=(4000,len(names)))
    raw=np.load(read(BASE/'base/COMPLETE.json')['components_path'],mmap_mode='r')
    baseline=np.asarray(raw[ids,:,0]).mean(1)*100
    def interval(delta):
        sums=np.bincount(assignment,weights=delta,minlength=len(names))
        samples=sums[draws].sum(1)/counts[draws].sum(1)
        return np.quantile(samples,[.025,.975]).tolist()
    values={};rows=[]
    for group in selected['groups']:
        models=[]
        for model in group['models']:
            receipt=read(main_rows(model)['TEST']['source']['path'])
            assert sha(receipt['result']['path'])==receipt['result']['sha256']
            with np.load(receipt['result']['path']) as payload:
                assert np.array_equal(payload['indices'],ids)
                models.append(payload['selected_per_noise'].mean(1))
        scores=np.stack(models);assert scores.shape==(3,len(ids))
        values[group['K']]=scores.mean(0);delta=values[group['K']]-baseline
        assert abs(float(scores.mean())-group['statistics']['TEST']['mean'])<1e-9
        bands=[]
        for label,mask in [('Base<70',baseline<70),('70≤Base≤90',(baseline>=70)&(baseline<=90)),('Base>90',baseline>90)]:
            bands.append(dict(group=label,scenes=int(mask.sum()),mean_delta=float(delta[mask].mean()),
                overall_contribution=float(delta[mask].sum()/len(ids))))
        rows.append(dict(K=group['K'],dose=group['dose'],delta_Base=float(delta.mean()),
            session95CI=interval(delta),bands=bands))
    for row in rows:
        delta=values[row['K']]-values[8]
        row.update(delta_selected_K8=float(delta.mean()),delta_K8_session95CI=interval(delta))
    result=dict(status='PASS_B13_IL_V1_EXPANDED_SESSION_STATISTICS',time=stamp(),source=ref(EXT/'EXPANDED_MAIN_SELECTION.json'),
        scenes=len(ids),sessions=len(names),resamples=4000,rows=rows,
        intervals_conditional_on_three_trained_policies=True,multiple_comparisons_adjusted=False,
        selected_workflow_comparison_not_pure_K_effect=True)
    atomic(out,result,True)
    return result


def sections(selected,stats):
    pair=read(BASE/'pairs/FINAL_ACCEPTANCE.json');groups=selected['groups']
    repeated=[];individual=[];first=[];oracle=[]
    first_models=[m for m in selected['models'] if m['seed']==20261026]
    assert len(first_models)==13
    for model in sorted(first_models,key=lambda m:(m['K'],m['dose'])):
        rows=main_rows(model)
        first.append([model['K'],model['dose'],model['epoch'],*[f(rows[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']],signed(rows['TEST']['delta'])])
        for pop in ['TRAIN','TUNE','TEST']:
            row=rows[pop];oracle.append([model['K'],model['dose'],pop,f(row['Oracle_PDMS']),f(row['PDMS'])])
    for group in groups:
        test=group['statistics']['TEST']
        repeated.append([group['K'],group['dose'],*[f(group['statistics'][p]['mean']) for p in ['TRAIN','TUNE','TEST']],
            f(test['training_seed_SD']),signed(test['delta']),f(test['Oracle_PDMS'])])
        for model in group['models']:
            rows=main_rows(model)
            individual.append([model['K'],model['dose'],model['seed'],model['epoch'],*[f(rows[p]['PDMS']) for p in ['TRAIN','TUNE','TEST']]])
    test=selected['statistics']['TEST'];highest=selected['highest_TEST_observation'];representative=selected['representative']
    intervals=table(['K','λ','TEST ΔBase','会话95%区间','相对已选K8','相对K8的95%区间'],[
        [row['K'],row['dose'],signed(row['delta_Base']),str([round(v,4) for v in row['session95CI']]),
         signed(row['delta_selected_K8']),str([round(v,4) for v in row['delta_K8_session95CI']])] for row in stats['rows']])
    bands=table(['K','Base五噪声组','场景数','组内ΔBase','对总分贡献'],[
        [row['K'],band['group'],band['scenes'],signed(band['mean_delta']),signed(band['overall_contribution'])]
        for row in stats['rows'] for band in row['bands']])
    trigger=selected['conditional_E2E_trigger_strictly_above92']
    condition=('<p>新增范围的最高合规普通观察超过92，已满足先前约定的条件消融触发门；实际执行与验收须以其独立报告为准，不能将本次触发当作消融已经完成。</p>' if trigger else
        '<p>扩大到K8／9／10／16／32后，最高合规普通观察仍未超过92，条件消融未触发。未执行不是消融的负面结果。</p>')
    sources=[BASE/'pairs/FINAL_ACCEPTANCE.json',BASE/'workflow/USER_GRID_FINAL_ACCEPTANCE.json',
        BASE/'workflow/MAIN_SELECTION.json',EXT/'PLAN.md',EXT/'ACCEPTANCE.json',EXT/'EXPANDED_MAIN_SELECTION.json',DEST/'SESSION_STATISTICS.json']
    return [
        ('结论与定位',f'<p>从官方IL出发，以同场景GT辅助优化构造共享D48修复专家，配合三步辅助行为预测和当前单前视选择。现已完整比较<b>K＝8、9、10、16、32</b>。按各K的完整验证结果确定力度，再按三训练种子验证均值确定K{selected["K"]}／λ{selected["dose"]}；其TEST均值为<b>{test["mean"]:.4f}</b>，IL Base为{test["Base_PDMS"]:.4f}，提升<b>{test["delta"]:+.4f}</b>。</p>'
            +f'<p>全部23个声明普通模型中的最高单模型观察为<b>{selected["highest_TEST"]:.4f}</b>，来自K{highest["K"]}／λ{highest["dose"]}／{highest["seed"]}／E{highest["epoch"]}。该最高观察使用TEST排序，与验证选出的三种子主结果分开。</p>'),
        ('干净配对与共同起点','<p>IL与RL的内部起点不同，PDMS与ePDMS的高质量条件也不同。本分支只使用同一官方IL、同一官方PDMS的优化结果，不搬用RL或IL／v2端点；871个同身份初始记录复用，另3666例补算。所有高质量端点均由当前IL动作头实际生成轨迹并评分验收。</p>'
            +table(['S0失败','高质量配对','加强搜索新增合格'],[[pair['failures'],pair['qualified'],pair['A64_added_qualified']]])
            +'<p>K9与K10直接复用这批配对、D48及有效计算，未引入额外合成数据、CEM或新的GT搜索。配对与构库只使用TRAIN。</p>'),
        ('比较配置与可复现训练','<p>K8／9／10比较λ＝1、1.5、2；K16／32比较λ＝1、1.5。力度同时缩放原生修复量及其限幅。所有库使用各自真实候选反馈，辅助模型从声明的原IL动作头与零适配开始，评分模块从原生DrivoR开始；直接三步训练四轮，再以自然完整TRAIN训练评分模块四轮。</p>'
            +table(['K','λ','首种子主轮','TRAIN','TUNE','TEST','TEST ΔBase'],first)
            +'<p>首轮固定20261026，各K按完整TUNE选择一档力度，再补20261027／28。小K沿用既有OOF算子筛选，大K使用已声明的组内独立选算子，因此跨K比较的是相应完整工作流；不能把全部差异仅归因于候选数量。</p>'),
        ('完整重复与验证选择',table(['K','λ','TRAIN均值','TUNE均值','TEST均值','TEST seed SD','TEST ΔBase','TEST Oracle'],repeated)
            +f'<p>统一验证代表：K{representative["K"]}／λ{representative["dose"]}／{representative["seed"]}／E{representative["epoch"]}。每个模型的主轮次均在完整TUNE上选择；三种子均值是独立单模型成绩的平均，不是部署集成。</p>'
            +detail('十五个重复组单模型与各自主轮次',table(['K','λ','训练种子','主轮','TRAIN','TUNE','TEST'],individual))
            +detail('会话配对区间与分数组贡献',intervals+f'<p>按{stats["sessions"]}个采集会话整组重采样{stats["resamples"]}次。区间以现有三个已训练模型为条件，不代表训练种子不确定性，未做多重比较校正。</p>'+bands)),
        ('修复能力与选择差距',detail('全部13套候选库的完整Oracle及普通选择',table(['K','λ','数据范围','Oracle','首种子普通选择'],oracle))
            +'<p>Oracle对每个候选的S0—S4先求均分，再事后选一个；普通模型只根据S0可见信息选定一个专家，并将其固定用于S0—S4。候选库提供好答案与模型能否选中是两个问题。</p>'+condition
            +'<p>原RL／v1.1正式核心三种子92.4074保持冻结；本报告不能将较低IL起点带来的更大增益，直接等同于更高最终分数。</p>'+bounds()),
        ('证据与版本',detail('可复核入口与SHA256',table(['证据','SHA256'],[[str(p),sha(p)] for p in sources]))
            +'<p>本报告将K9／10与既有K8／16／32按同一研究问题合并。原13模型范围的科学验收和旧报告恢复账本保留；新旧报告SHA与备份路径另存于本扩展的report_merge_v1，不改写历史选模或实验结果。</p>')]


def render():
    check_code();selected=load();stats=statistics(selected);body=sections(selected,stats)
    report=W/'doc/work-output'/ROOT.name/NAME
    before=ref(report);registry=ROOT/'resources/REPORT_FINALIZATION_EXTENSIONS.json';reg=read(registry)
    old=reg['finalized_files'][NAME]
    assert old['artifact']==before,'Preserve and reconcile any newer report first'
    DEST.mkdir(parents=True,exist_ok=True)
    backup=DEST/('BEFORE_'+NAME)
    assert not (DEST/'REPORT_MERGE_ACCEPTANCE.json').exists(),'Already merged; create a new version for any revision'
    if not backup.exists():backup.write_bytes(report.read_bytes())
    assert sha(backup)==before['sha256']
    ledger=ROOT/'report_rebuild_final_v2/REPORT_REPLACEMENT_LEDGER.json';old_ledger=ref(ledger)
    artifact=write(NAME,'IL／v1.1：干净配对、专家数量与完整方法重建',body,finalizing=True,
        notice='K8／9／10／16／32的完整工作流及必要重复均已验收；普通选择、事后Oracle与TEST最高观察分别报告。')
    validation=validate_html(artifact['path'])
    text=Path(artifact['path']).read_text()
    for value in [selected['statistics']['TEST']['mean'],selected['highest_TEST']]:assert f(value) in text
    assert 'K＝8、9、10、16、32' in text
    reg['finalized_files'][NAME]=dict(old,artifact=artifact,previous_document=before,
        extension_acceptance=ref(EXT/'ACCEPTANCE.json'),expanded_selection=ref(EXT/'EXPANDED_MAIN_SELECTION.json'),
        merge_code=ref(Path(__file__).resolve()),HTML_validation=validation)
    atomic(registry,reg)
    assert ref(ledger)==old_ledger
    atomic(DEST/'REPORT_MERGE_ACCEPTANCE.json',dict(status='PASS_B13_IL_V1_K9_K10_MERGED_ORIGINAL_REPORT',time=stamp(),
        before=before,backup=ref(backup),artifact=artifact,expanded_selection=ref(EXT/'EXPANDED_MAIN_SELECTION.json'),
        statistics=ref(DEST/'SESSION_STATISTICS.json'),HTML_validation=validation,
        original_recovery_ledger_unchanged=old_ledger,old_scientific_acceptances_unchanged=True),True)
    print('IL_V1_K9_K10_REPORT_MERGED',artifact,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['render','preview']);a=p.parse_args()
    if a.action=='render':render()
    else:
        selected=load();stats=statistics(selected)
        print('REPORT_SECTIONS_READY',[(title,len(body)) for title,body in sections(selected,stats)],flush=True)
