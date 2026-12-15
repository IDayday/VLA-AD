"""Stage the two required K experiments in the existing report after acceptance.

No task submission, resource release, or final-delivery marker is performed.
Historical report bytes and sections remain recoverable in a verified backup.
"""
from pathlib import Path
import datetime
import hashlib
import html
import json
import re

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'


def read(p):
    return json.loads(Path(p).read_text())


def ref(p):
    p = Path(p).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def table(headers, rows, left=()):
    def cells(tag, row):
        return ''.join(f'<{tag}' + (' class="left"' if i in left else '') + '>' +
                       html.escape(str(v)) + f'</{tag}>' for i, v in enumerate(row))
    return '<div class="scroll"><table><thead><tr>' + cells('th', headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + cells('td', row) + '</tr>' for row in rows) + \
        '</tbody></table></div>'


def main():
    ready = OUT / 'resources/RESULTS_READY_V1.json'
    assert read(ready)['status'] == 'PASS_K23_MODELS_ORACLES_AND_RAW_PERFORMANCE_READY'
    records = []
    for K in [2, 3]:
        cfg_path = OUT / 'configs' / f'K{K}.json'
        cfg = read(cfg_path)
        acceptance_path = R / 'accepted' / (cfg['name'] + '.json')
        accepted = read(acceptance_path)
        assert accepted['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
        assert accepted['config'] == ref(cfg_path)
        assert cfg['K'] == K and cfg['seed'] == 20261027 and cfg['lambda_fixed'] == 1
        assert cfg['course'] == 'DIRECT3' and cfg['epochs'] == 4
        assert accepted['single_training_seed'] and accepted['model_chosen_by_full_TUNE']
        deployment_path = R / f'deployment_amended_v1/A5_K{K}/ACCEPTANCE.json'
        deployment = read(deployment_path)
        assert deployment['status'] == 'PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
        assert deployment['raw_images_and_vehicle_state_each_request']
        assert deployment['five_noise_output_validation'] and deployment['scoring_view'] == 'front'
        assert len(deployment['replicas']) == 16 and deployment['record']['scenes'] == 128
        measured = []
        for stage in ['train', 'predict', 'score']:
            path = Path(cfg['workflow_root']) / 'measured_stages' / (stage + '_v1.json')
            value = read(path)
            assert value['status'] == 'COMPLETE_K23_MEASURED_STAGE'
            assert value['allocated_GPU_count'] == 16 and value['scientific_kernels_unchanged']
            measured.append(dict(source=ref(path), **value))
        records.append(dict(K=K, config=ref(cfg_path), accepted=accepted,
                            acceptance=ref(acceptance_path), deployment=deployment,
                            deployment_source=ref(deployment_path), measured=measured))
    report = R.parent / 'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
    original = report.read_text()
    assert 'id="k23-required-extension"' not in original
    start = original.index('id="capacity"')
    cut = original.index('<h3>强K1', start)
    capacity = original[start:cut]
    assert capacity.count('</tbody></table></div>') == 1
    new_rows = []
    result_rows = []
    performance = []
    costs = []
    for row in records:
        K = row['K']; a = row['accepted']; metrics = a['population_metrics']
        oracle = {o['population']: o for o in a['Oracle']}
        test = metrics['TEST']; lo, hi = a['TEST_session_paired_95pct']
        new_rows.append('<tr><td class="left">K' + str(K) + '固定中心</td><td>S0固定</td>' +
            ''.join('<td>' + f'{metrics[p]["ePDMS"]:.4f}' + '</td>' for p in ['TRAIN', 'TUNE', 'TEST']) +
            '<td>' + f'{test["delta"]:+.4f}' + '</td><td>' + f'{a["main_TEST_delta"]:+.4f}' +
            '</td><td>' + f'{oracle["TEST"]["Oracle_ePDMS"]:.4f}' + '</td><td>[' +
            f'{lo:+.4f}, {hi:+.4f}' + ']</td></tr>')
        for p, n in [('TRAIN', 85813), ('TUNE', 17475), ('TEST', 12146)]:
            result_rows.append([f'K{K}', p, n, a['epoch'], f'{metrics[p]["ePDMS"]:.4f}',
                                f'{metrics[p]["delta"]:+.4f}', f'{oracle[p]["Oracle_ePDMS"]:.4f}'])
        dep = row['deployment']['record']
        performance.append([f'K{K}', f'{dep["latency_ms"]["P50"]:.2f}',
            f'{dep["latency_ms"]["P95"]:.2f}', f'{dep["P50_difference_vs_Base_ms"]:+.2f}',
            f'{dep["P50_factor_vs_Base"]:.3f}', f'{dep["P50_difference_vs_new_main_ms"]:+.2f}',
            f'{dep["peak_allocated_GiB"]:.3f}', dep['maximum_true_PDMS_difference']])
        for stage in row['measured']:
            costs.append([f'K{K}', stage['stage'], f'{stage["measured_wall_seconds"]/3600:.3f}',
                f'{stage["model_kernel_GPU_hours"]:.3f}',
                f'{stage["actual_parent_and_reaped_children_CPU_seconds"]/3600:.3f}',
                stage['updated_parameters'], stage['global_optimizer_updates'],
                stage['valid_training_exposures'], '未记录'])
    # Ordered K curve, while preserving every existing K1/K4/K8/K16/main row.
    anchor = '<tr><td class="left">K4固定中心</td>'
    assert capacity.count(anchor) == 1
    capacity_new = capacity.replace(anchor, ''.join(new_rows) + anchor, 1)
    text = '<div id="k23-required-extension"><h3>K2／K3：补齐少量专家的匹配工作流</h3>'
    text += '<p>两组都从声明的原生IL动作头与零噪声适配、原生Nav1评分初始化重新训练，不沿用旧选择器。共同配对池、D48、λ1、固定中心算子、真实TRAIN、32768例行为教师、直接三步四轮及评分四轮与既有K曲线一致；每个K使用自己真实候选反馈。主结果为训练种子20261027、完整TUNE在E0—E4选出的权重；S0决定每场景固定专家，实际原G五步执行S0—S4。</p>'
    text += table(['配置', '集合', '场景', 'TUNE选中epoch', '普通ePDMS', '相对IL Base', '候选反馈Oracle'], result_rows)
    text += '<p class="note">Oracle使用本库真实候选及完整邻接EC联合求解，五噪声下每场景固定一个专家；普通策略也重新聚合自身实际混合策略EC。两者评价口径一致，但Oracle事后可见真实反馈，普通选择不可见，因此差距不等于普通输入下一定能学会追回的收益。每组一个训练种子，会话区间不替代多训练种子方差；本次没有据TEST挑选或删除K2、K3。</p>'
    text += '<details><summary>相同原图面板的端到端性能与数值验收</summary><p>128个预先固定场景、batch1、32次暖机、5次计时重复；16张同型号卡各自独立重复，主值事先固定card0，不挑最快卡。每请求重做原JPEG与车辆状态处理；不以缓存输入代替端到端计时。候选联合评分，只执行选中原G五步，辅助三步不复用为原G前缀。计时重复不是动作噪声；输出另按S0—S4验证。分段与重叠保留在证据中，不简单相加。</p>'
    text += table(['配置', 'P50 ms', 'P95 ms', '相对Base ms', '相对Base倍数', '相对主方法 ms', '峰值分配GiB', '最大真实分差'], performance)
    text += '</details><details><summary>训练、推理评价成本及来源</summary><p>下表按本组未改科学内核的真实16卡任务计时。评分阶段含规定的完整TUNE及最终TRAIN／TEST；其总卡时不能冒充纯评分训练卡时。构库、候选反馈、共享前置与原图计时独立保存在公开任务记录中，不包含填充。旧训练内核没有逐卡峰值显存回执，明确记缺失，不拿DSW峰值代替。CPU是父进程与已回收子进程的忙时，非预留核时。</p>'
    text += table(['配置', '阶段', '任务墙钟h', '内核分配GPU-h', '已记录CPU-h', '更新参数', '更新步数', '有效训练曝光', '训练峰值显存'], costs, left=(1,))
    sources = [dict(K=r['K'], config=r['config'], scientific=r['acceptance'], deployment=r['deployment_source'],
                    measured=[s['source'] for s in r['measured']]) for r in records]
    text += '<pre>' + html.escape(json.dumps(sources, ensure_ascii=False, indent=2)) + '</pre></details></div>'
    updated = original[:start] + capacity_new + text + original[cut:]
    assert updated.count('id="k23-required-extension"') == 1
    # Removing only the declared additions recovers the original report exactly.
    check = updated.replace(text, '', 1)
    for added in new_rows:
        assert check.count(added) == 1
        check = check.replace(added, '', 1)
    assert check == original
    folder = OUT / 'analysis/report_v1'
    folder.mkdir(parents=True, exist_ok=False)
    before = folder / 'FORMAL_REPORT_BEFORE_K23.html'
    before.write_bytes(report.read_bytes())
    assert ref(before)['sha256'] == ref(report)['sha256']
    staged = folder / 'ablation_comprehensive_with_K23.html'
    staged.write_text(updated)
    proof = dict(status='STAGED_K23_COMPLETE_RESULTS_REQUIRES_INDEPENDENT_QA',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        report=ref(staged), previous=ref(report), backup=ref(before), sources=sources,
        only_capacity_K2_K3_additions=True, all_prior_report_content_preserved=True,
        final_delivery_and_node_release_not_authorized=True)
    with (folder / 'STAGED.json').open('x') as f:
        json.dump(proof, f, ensure_ascii=False, indent=2); f.write('\n')
    print('K23_REPORT_STAGED_REQUIRE_INDEPENDENT_QA', staged, flush=True)


if __name__ == '__main__':
    main()
