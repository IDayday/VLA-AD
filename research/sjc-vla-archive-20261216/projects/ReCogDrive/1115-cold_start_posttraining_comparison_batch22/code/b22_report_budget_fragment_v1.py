"""Budget results are publishable independently of sufficient-course completion."""
from b22_common_v1 import *


def fragment():
    reference = read(ROOT/'manifests/G1_REFERENCE_V1.json')
    scores = reference['scores']
    rows = ['<tr><td>G1表征修复</td><td>冻结参照</td><td>199.9401</td><td>2,462.9392</td><td>—</td>'+''.join('<td>'+format(scores[p],'.4f')+'</td>' for p in ['TRAIN','TUNE','TEST'])+'<td>已交付</td></tr>']
    completed = tests = 0
    for group in GROUPS:
        folder = ROOT/'acceptance'/group
        freeze = folder/'BUDGET_FREEZE_ACCEPTANCE_V1.json'
        if not freeze.exists():
            rows.append('<tr><td>'+group+'</td><td colspan="8">预算边界尚未形成完整验证结果；达到边界即冻结、优先终评，不等待充分训练</td></tr>')
            continue
        chosen = read(ROOT/'selection'/group/'BUDGET_REPRESENTATIVE_V1.json')['selected']
        cpath = folder/'BUDGET_COSTS_V1.json'
        cost = read(cpath) if cpath.exists() else None
        pop_file = folder/'BUDGET_SCORES_V1.json'
        test_file = folder/'BUDGET_TEST_V1.json'
        values = {}
        if pop_file.exists() or test_file.exists():
            data = read(pop_file if pop_file.exists() else test_file)
            assert data['sufficient_training_not_a_dependency'] and data['no_TEST_control_of_training_selection']
            record = next(v for v in data['rows'] if v['role'] == 'budget_selected')
            assert record['update'] == chosen['update'] and record['weights'] == chosen.get('weights')
            values = {v['population']:v['ePDMS'] for v in record['metrics']}
            tests += 1
            completed += int(pop_file.exists())
        per = read(ROOT/'configs'/group/'FORMAL_V1.json')['updates_per_epoch']
        bound = read(freeze)['first_over_update']
        prefix = 'E'+format(bound/per,'.2f') if bound else '充分课程先结束'
        paid = format(cost['actual_paid_construction_GPU_hours'],'.4f') if cost else '成本验收中'
        pf = format(cost['construction_PFLOPs'],',.4f') if cost else '验收中'
        population_cells = ''.join('<td>'+format(values[p],'.4f')+'</td>' if p in values else '<td>'+('终评中' if p != 'TUNE' else format(chosen['ePDMS'],'.4f'))+'</td>' for p in ['TRAIN','TUNE','TEST'])
        status = '三集合已交付' if pop_file.exists() else 'TEST已交付，TRAIN继续' if test_file.exists() else '模型已冻结，终评优先执行'
        rows.append('<tr><td>'+group+'</td><td>'+prefix+'</td><td>'+paid+'</td><td>'+pf+'</td><td>E'+format(chosen['update']/per,'.2f')+'</td>'+population_cells+'<td>'+status+'</td></tr>')
    return '<section id="budget-delivery"><h2>同预算结果独立交付：TEST '+str(tests)+'／4，三集合 '+str(completed)+'／4</h2><p><b>这张表不等待充分训练收尾。</b>按照既定规则，以必要冷启动、训练及规定完整TUNE累计达到199.9401 GPU-h的首个越界检查点为边界，完整验证齐全后立即冻结预算代表，并优先完成TEST和TRAIN终评。两条充分课程仍连续进行，后续权重不能回改本表代表。</p><table><tr><th>路线</th><th>预算候选截止</th><th>实际构建＋选模／GPU-h</th><th>构建计算量／PFLOPs</th><th>TUNE选中轮次</th><th>TRAIN</th><th>TUNE</th><th>TEST</th><th>交付状态</th></tr>'+''.join(rows)+'</table><p class="notice">保留事前“首个越界点允许参与”的规则；实际超过200的部分如实报告，不能称精确等预算。LR搜索、工程和冻结后的终评另外列账，不用选中早期权重的前缀替代选模总成本。TEST仍为12,146场景、S0—S4及完整官方邻帧重聚合，只在TUNE冻结之后评价；TEST不控制充分训练的课程、学习率和收尾。</p></section>'
