"""Joint delivery for two native IL/v2 ordinary end-to-end ablations."""
from b13_common import *
import argparse

BASE = ROOT / 'supplement_20261106_e2e'


def read_models(models, population):
    import numpy as np
    ids = np.array(read(NV / 'resources/DATA.json')['indices'][population]); values = []
    for model in models:
        row = next(r for r in model['rows'] if r['population'] == population and r.get('main', True))
        receipt = read(row['source']['path'])
        assert ref(receipt['result']['path']) == receipt['result']
        with np.load(receipt['result']['path']) as z:
            assert np.array_equal(z['indices'], ids)
            values.append(z['selected_per_noise'].mean(1))
    assert len(values) == 3
    return np.stack(values)


def main():
    check_code(); import numpy as np
    from b13_report import write, table
    from b13_finalize_reports import validate_html
    main = read(RUN / 'workflow/MAIN_SELECTION.json')
    core = next(g for g in read(RUN / 'workflow/FINAL_ACCEPTANCE.json')['groups'] if g['K'] == 10 and g['dose'] == 1.5)
    light_path = BASE / 'IL_v2_light/ACCEPTANCE.json'; full_path = BASE / 'IL_v2_full384/ACCEPTANCE.json'
    light, full = read(light_path), read(full_path)
    assert light['status'] == 'PASS_SUPPLEMENT_IL_V2_LIGHT_FULL_ORDINARY_THREE_SEEDS'
    assert full['status'] == 'PASS_SUPPLEMENT_IL_FULL384_NATIVE_FULL_THREE_SEEDS'
    geometry_path=BASE/'IL_v2_full384/engineering/DIRECTION_CHANGE_AUDIT.json'
    geometry=read(geometry_path)
    assert geometry['status']=='MEASURED_MATCHED_LIBRARY_PHYSICAL_DIRECTION_CHANGE'
    cross_path=BASE/'IL_v2_full384/CROSS_POLICY_INDEPENDENT_GATE.json'
    assert read(cross_path)['status']=='PASS_SUPPLEMENT_IL_FULL384_BOTH_NONBASE_OFFICIAL_POLICY_EDGES'
    assert read(BASE / 'IL_v2_light/REPORT_DELIVERY.json')['status'] == 'PASS_SUPPLEMENT_IL_V2_LIGHT_REPORT'
    populations = ['TRAIN', 'TUNE', 'TEST']; rows = []; repeats = []
    for name, collection in [('正式D48／三步', core), ('D48／直接读出', light), ('全384／三步', full)]:
        for pop in populations:
            vector = read_models(collection['models'], pop); values = vector.mean(1)
            stats = main['statistics'][pop]; base = stats['Base_ePDMS']
            rows.append([name, pop, f'{values.mean():.4f}', f'{values.std(ddof=1):.4f}',
                         f'{values.mean()-base:+.4f}', f'{values.mean()-stats["mean"]:+.4f}'])
        for m in collection['models']:
            repeats.append([name, m['seed'], m['epoch'], *[f'{read_models([m,m,m],p)[0].mean():.4f}' for p in populations]])
    meta = read(NV / 'resources/DATA.json'); ids = meta['indices']['TEST']
    sessions = np.array([meta['rows'][int(i)]['session'] for i in ids]); names, inverse = np.unique(sessions, return_inverse=True)
    draws = np.random.default_rng(2026110602).integers(len(names), size=(5000,len(names)))
    counts = np.bincount(inverse); reference = read_models(core['models'],'TEST').mean(0); intervals=[]
    for label, collection in [('直接读出−正式三步',light),('全384−正式D48',full)]:
        delta = read_models(collection['models'],'TEST').mean(0)-reference
        sums = np.bincount(inverse,weights=delta)
        ci = np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist()
        intervals.append(dict(comparison=label,delta=float(delta.mean()),session95CI=ci,sessions=len(names),draws=5000))
    oracle_rows=[]
    for label,path in [('正式D48',RUN/'full_feedback/v1/K10/merged/v1/L1/COMPLETE.json'),
                       ('全384',BASE/'IL_v2_full384/feedback/K10/merged/v1/L0/COMPLETE.json')]:
        bank=read(path)
        assert bank['K']==10 and bank['dose']==1.5 and bank['scenes']==115434
        for row in bank['rows']:
            oracle_rows.append([label,row['population'],f'{row["Base_ePDMS"]:.4f}',f'{row["Oracle_ePDMS"]:.4f}',f'{row["delta"]:+.4f}'])
    original=ref(W/'doc/work-output'/ROOT.name/'supplement_il_v2_e2e.html')
    archive=BASE/'report_merge_v1/previous_light_only.html';archive.parent.mkdir(parents=True,exist_ok=True)
    with archive.open('xb') as stream:stream.write(Path(original['path']).read_bytes())
    assert ref(archive)['sha256']==original['sha256']
    conclusion='；'.join(f'{v["comparison"]}为{v["delta"]:+.4f}分，95%会话区间[{v["session95CI"][0]:+.4f},{v["session95CI"][1]:+.4f}]' for v in intervals)+'。'
    report=write('supplement_il_v2_e2e.html','IL／v2核心补充消融：行为读出与干预空间',[
        ('完整普通结果','<p>'+conclusion+'</p>'+table(['方案','范围','ePDMS均值','seed SD','ΔBase','Δ正式核心'],rows)
         +'<p>固定IL／v2正式K10、整体力度1.5、单前视。三seed分别由完整TUNE选轮；S0选择一个专家，固定沿用S0—S4。上表使用实际混合政策的完整ePDMS，包含相邻场景EC，不是Oracle或固定Base邻居条件分数。原正式主结果保留不改。</p>'),
        ('两个比较分别问什么',table(['比较','固定条件','限制'],[
            ['直接读出 vs 三步','同D48专家、反馈、自然真实数据、32768×4轮行为训练、85813×4轮评分训练','直接读出随机初始化两层256维注意力、约185万参数、lr1e−4；三步继承原IL动作头、lr1e−5，比较整套编码方案'],
            ['全384 vs D48','同2386配对、原K10成员与运行顺序、全部centroid_D0、alpha2/cap2D0、力度1.5、课程和初始化','只取消D48投影；保持固定中心算子，不声称覆盖全384所有条件算子的潜力']])
         +'<p>两组都重新训练自己的辅助模型和选择器，使用各自真实反馈；不沿用其他库的旧联合分数。原驾驶模型不更新，在线最终只执行所选原动作头分支。</p>'),
        ('空间改变后的离线上限',table(['库','范围','Base','Oracle ePDMS','Oracle ΔBase'],oracle_rows)
         +'<p>Oracle使用五噪声场景固定选择及相邻政策EC的同一正式求解协议，属于事后上限；直接读出与正式D48共享候选上限。应同时看训练／测试上限和普通结果，不能只据训练拟合或Oracle确定方法。</p>'
         +'<p>还要看本次空间对照实际改动有多大：取消投影后，十个固定中心方向与正式方向的余弦仍为'
         +f'{min(r["cosine"] for r in geometry["rows"]):.4f}—{max(r["cosine"] for r in geometry["rows"]):.4f}'
         +'，夹角约3.8—9.0度，物理RMS相同。因此这是同一固定中心算子族的较小方向变化，不能把两库成绩接近扩大成“任意全维拟合都不会过拟合”，也不能把结果全部归因于维度本身。</p>'
         +'<details><summary>十个实际干预方向的变化</summary>'
         +table(['候选列','与D48方向余弦','夹角 / 度','正式RMS','全维RMS','差分RMS'],[
             [r['candidate_column'],f'{r["cosine"]:.5f}',f'{r["angle_degrees"]:.2f}',f'{r["core_RMS"]:.5f}',f'{r["new_RMS"]:.5f}',f'{r["difference_RMS"]:.5f}'] for r in geometry['rows']])+'</details>'),
        ('训练重复与区间',table(['方案','seed','TUNE选轮','TRAIN','TUNE','TEST'],repeats)
         +'<p>区间按TEST采集会话整组重采样5000次，对三seed场景收益均值作配对；训练seed标准差与会话区间分开。三seed均值不是部署集成。历史TEST已反复使用，不称新盲测；未新增IL部署计时。</p>'),
        ('验收及边界','<details><summary>工程门、来源和版本</summary><p>两组均有DSW单卡、真实16卡、全量覆盖、冻结参数和真实政策分数独立复算。全384首先重建原D48中心，最大误差8.9e−16后才取消投影；未重新聚类或搜索力度。所有配置、反馈和逐例结果保存在<code>'+str(BASE)+'</code>。先完成的直接读出报告已备份，并登记本次合并来源，不覆盖其历史回执。</p></details>')],
        finalizing=True,notice='正式核心的补充完整端到端消融；原主方法与历史结果均保留。')
    atomic(BASE/'REPORT_DELIVERY.json',dict(status='PASS_SUPPLEMENT_IL_V2_COMBINED_REPORT',time=stamp(),report=report,
        sources=[ref(light_path),ref(full_path)],original_light_report=original,backup=ref(archive),
        physical_direction_change=ref(geometry_path),both_nonBase_official_EC_gate=ref(cross_path),
        TEST_session_intervals=intervals,HTML_validation=validate_html(report['path'])),True)
    print('IL_V2_SUPPLEMENT_COMBINED_REPORT_PASS',flush=True)


def dispatch():
    tasks=[submit('b13_sup_il_combined_report',Path(__file__).resolve(),['report'],cpu=24,priority=119,
        needs=[need(BASE/'IL_v2_light/REPORT_DELIVERY.json','PASS_SUPPLEMENT_IL_V2_LIGHT_REPORT'),
               need(BASE/'IL_v2_full384/ACCEPTANCE.json','PASS_SUPPLEMENT_IL_FULL384_NATIVE_FULL_THREE_SEEDS')])]
    atomic(ROOT/'resources/submissions/supplement_IL_combined_report_v1.json',dict(time=stamp(),tasks=tasks),True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['report','dispatch']);a=p.parse_args();main() if a.action=='report' else dispatch()
