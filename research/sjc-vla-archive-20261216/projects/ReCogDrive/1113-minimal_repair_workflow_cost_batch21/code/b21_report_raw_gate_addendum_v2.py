"""Disclose the stronger G2 raw-input behavior proof in the final report."""
from b21_common_v1 import *
import html


def main():
    final = read(ROOT / 'acceptance/FINAL_DELIVERY_V1.json')
    gatepath = ROOT / 'G2_INITIAL_ONLY/deployment/v2/SEMANTIC_REPLAY.json'
    gate = read(gatepath)
    assert gate['status'] == 'PASS_B21_G2_STRONGER_BEHAVIOR_REPLAY'
    assert gate['strict_original_score_vector_gate_passed'] is False
    check = gate['full_TUNE_F_singleton_comparison']
    assert check['scenes'] == 17475 and not check['changed_choices']
    assert len(gate['rows']) == 4
    assert all(len(r['final_original_G_all_five_noises']) == 5 and
        all(n['bitwise_equal'] for n in r['final_original_G_all_five_noises']) for r in gate['rows'])
    report = Path(final['report']['path']); assert ref(report) == final['report']
    original = report.read_text()
    score = max(r['maximum_errors']['scores'] for r in gate['rows'])
    block = '<details id="raw-g2-behavior-proof"><summary>G2原图部署：严格分数门失败与额外行为核查</summary>'
    block += ('<p>G2最初四例原图检查中，评分向量最大差为' + f'{score:.10f}' +
        '，略超原设0.0002；该严格门没有通过，原日志完整保留，未改称通过。原图接口、场景、车辆状态与物理专家偏置一致，差别发生在不同批次形状的候选摘要／评分浮点运算。</p>')
    block += ('<p>随后采用单独的行为核查：同四例原图的专家选择完全相同，S0—S4共20条最终原G五步轨迹均逐位一致；另将全部17,475例TUNE已保存候选摘要以单场景送入F，始终联合评价33个候选，与正式批量F选择全部一致。后者评分向量最大差为' +
        f'{check["max_score_error"]:.10f}' +
        '。这项核查以选择及实际输出为依据，没有调高原评分epsilon后重标严格门通过；权重、候选库、排序公式、噪声及Runtime均未改。</p>')
    block += ('<p>该结论只覆盖四例完整原图及全TUNE缓存候选的批形状比较，不冒充全TEST原图重测或新的时延基准。完整TRAIN/TUNE/TEST成绩仍来自各自真实最终策略评价。另一次补充检查的批次维度处理错误，以及逐例重复读取NPZ导致的低效，均保留旧代码与记录；修正只涉及DSW检查，不更改正式计算。DSW这些工程尝试与DLC构建／训练成本分开，未虚报为零成本。</p><pre>' +
        html.escape(json.dumps(dict(gate=ref(gatepath), strict_failure=gate['strict_failure_log'],
            checker_shape_failure=ref(ROOT / 'engineering/G2_DEPLOYMENT_SEMANTIC_V2_CHECKER_FAILURE.json'),
            input_preload_optimization=ref(ROOT / 'engineering/G2_DEPLOYMENT_SINGLETON_IO_FIX_V4.json')),
            ensure_ascii=False, indent=2)) + '</pre></details>')
    anchor = '<section id="limits">'; assert original.count(anchor) == 1
    updated = original.replace(anchor, block + anchor, 1)
    assert updated.replace(block, '', 1) == original
    folder = ROOT / 'analysis/final_report_raw_gate_v2'; folder.mkdir(exist_ok=False)
    backup = folder / 'REPORT_BEFORE.html'; backup.write_bytes(report.read_bytes())
    assert ref(report) == final['report']
    temp = report.with_name(report.name + '.raw-proof.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(updated); os.replace(temp, report)
    save(ROOT / 'acceptance/FINAL_DELIVERY_V2.json', dict(final,
        time=stamp(), report=ref(report), previous_delivery=ref(ROOT / 'acceptance/FINAL_DELIVERY_V1.json'),
        previous_report_snapshot=ref(backup), raw_input_behavior_supplement=ref(gatepath),
        all_original_scientific_and_cost_results_preserved=True,
        strict_score_gate_failure_disclosed_not_hidden=True))
    print('B21_FINAL_RAW_BEHAVIOR_PROOF_DISCLOSED', flush=True)


if __name__ == '__main__':
    main()
