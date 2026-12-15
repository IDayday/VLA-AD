"""Render independently accepted full-population outcomes only, never partial means."""
from b22_common_v1 import *
import html


def fragment():
    rows = []
    groups = []
    reference = read(ROOT/'manifests/G1_REFERENCE_V1.json')['scores']
    base = read(ROOT/'manifests/COMMON_IL_BASE_REFERENCE_V1.json')['scores']
    rows.append('<tr><td>原始IL Base</td><td>公开参照</td><td>0</td>'+''.join('<td>'+format(base[p],'.4f')+'</td>' for p in ['TRAIN','TUNE','TEST'])+'<td>0.0000</td><td>—</td></tr>')
    rows.append('<tr><td>G1表征修复</td><td>已冻结工作流</td><td>原参照</td>'+''.join('<td>'+format(reference[p],'.4f')+'</td>' for p in ['TRAIN','TUNE','TEST'])+'<td>'+format(reference['TEST']-base['TEST'],'+.4f')+'</td><td>0.0000</td></tr>')
    completed = 0
    for group in GROUPS:
        source = ROOT/'acceptance'/group/'FINAL_SCORES_V1.json'
        if not source.exists():
            rows.append('<tr><td>'+group+'</td><td colspan="7">完整TRAIN／TUNE／TEST独立验收尚未完成</td></tr>')
            continue
        accepted = read(source)
        assert accepted['status'] == 'PASS_B22_FROZEN_SELECTION_AND_FULL_SCORES_COST_AUDIT_STILL_SEPARATE'
        assert accepted['all_required_population_coverage'] and accepted['no_TEST_control_of_training_or_selection']
        completed += 1
        per = read(ROOT/'configs'/group/'FORMAL_V1.json')['updates_per_epoch']
        covered = set()
        for role,label in [('budget_selected','预算口径'),('sufficient_selected','充分训练口径')]:
            r = next(v for v in accepted['rows'] if v['role'] == role)
            metric = {v['population']:v for v in r['metrics']}
            assert set(metric) == {'TRAIN','TUNE','TEST'}
            values = ''.join('<td>'+format(metric[p]['ePDMS'],'.4f')+'</td>' for p in ['TRAIN','TUNE','TEST'])
            rows.append('<tr><td>'+group+'</td><td>'+label+'</td><td>'+format(r['update']/per,'.2f')+'</td>'+values+'<td>'+format(metric['TEST']['delta_Base'],'+.4f')+'</td><td>'+format(metric['TEST']['ePDMS']-reference['TEST'],'+.4f')+'</td></tr>')
            fingerprint = r['weights']['sha256'] if r.get('weights') else 'original_IL'
            if fingerprint in covered:
                continue
            covered.add(fingerprint)
            cohort = []
            for pop in ['TRAIN','TUNE','TEST']:
                for c in metric[pop]['cohorts']:
                    cohort.append('<tr><td>'+pop+'</td><td>'+html.escape(c['group'])+'</td><td>'+str(c['scenes'])+'</td><td>'+format(c['population_fraction']*100,'.2f')+'%</td><td>'+('—' if c['delta'] is None else format(c['delta'],'+.4f'))+'</td><td>'+format(c['contribution'],'+.4f')+'</td><td>'+('—' if c['decline_fraction'] is None else format(c['decline_fraction']*100,'.2f')+'%')+'</td></tr>')
            interval = metric['TEST']['session_bootstrap_95_percent']
            groups.append('<details><summary>'+group+' · '+label+'：收益来自哪些场景</summary><p>按原始Base的五噪声均分固定分组，与BAL训练时S0＜70的名单区别。变化是模型相对Base的真实ePDMS；贡献已乘场景占比，三组相加等于总体变化。</p><table><tr><th>范围</th><th>Base质量组</th><th>场景</th><th>占比</th><th>组内变化</th><th>总体贡献</th><th>下降场景比例</th></tr>'+''.join(cohort)+'</table><p>TEST相对Base的会话配对bootstrap 95%区间：['+format(interval[0],'+.4f')+', '+format(interval[1],'+.4f')+']。这是场景会话抽样不确定性，不能当作训练种子稳定性；每条路线仅一个正式训练种子。</p><p class="small muted">独立验收：<code>'+str(source)+'</code>。模型由TUNE冻结后才取得TEST，不能据此重新选择LR、权重或收尾。</p></details>')
    return '<section id="accepted-outcomes"><h2>完整终评：已验收'+str(completed)+'／4条后训练路线</h2><p>只填写已经完成三集合独立验收的模型；缺少任一集合就保留待完成。预算和充分课程即使选中同一权重也分别标口径，群体表对同一权重只展示一次。以下是单训练种子结果。</p><table><tr><th>方法</th><th>口径</th><th>选中轮次</th><th>TRAIN</th><th>TUNE</th><th>TEST</th><th>TEST相对Base</th><th>TEST相对G1</th></tr>'+''.join(rows)+'</table><p class="notice">分数验收与成本验收分开。选中早期权重的训练前缀，不等于找到它所花的完整课程；完整费用仍按构建、规定TUNE、搜索、工程与终评逐项核算。后训练结果不能概括所有可行的后训练方法上限。</p>'+''.join(groups)+'</section>'
