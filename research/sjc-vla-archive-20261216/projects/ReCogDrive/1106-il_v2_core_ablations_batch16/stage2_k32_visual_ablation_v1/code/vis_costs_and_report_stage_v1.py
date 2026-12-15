"""Stage complete visual evidence without overwriting a concurrently edited report."""
from vis_common_v1 import *
import datetime
import html


def table(headers, rows, left=()):
    def line(tag, row):
        return '<tr>' + ''.join('<' + tag + (' class="left"' if i in left else '') + '>' +
            html.escape(str(x)) + '</' + tag + '>' for i, x in enumerate(row)) + '</tr>'
    return '<div class="scroll"><table><thead>' + line('th', headers) + '</thead><tbody>' + \
        ''.join(line('td', r) for r in rows) + '</tbody></table></div>'


def ledger():
    pool = Path('/mnt/workspace/compute-pool/pools/main'); rows = []
    for path in sorted((pool / 'tasks').glob('b16_vis_k32_*.json')):
        task = read(path); ident = task['id']
        start_path = pool / 'claims' / ident / 'STARTED.json'
        if not start_path.exists():
            continue
        start = read(start_path); result_path = pool / 'results' / (ident + '.json')
        if not result_path.exists():
            raise AssertionError(('Visual task still running at cost finalization', ident))
        result = read(result_path)
        seconds = (datetime.datetime.fromisoformat(result['time']) - datetime.datetime.fromisoformat(start['time'])).total_seconds()
        mode = 'NO_DINO' if '_no_dino_' in ident else 'REUSE_RCD' if '_reuse_rcd_' in ident else 'SHARED_PACK'
        if '_raw_' in ident:
            stage = 'raw_deployment'
        elif '_F_four_' in ident:
            stage = 'F_training'
        elif '_full_TUNE_' in ident or '_F_freeze_' in ident:
            stage = 'full_TUNE_and_selection'
        elif '_final_train_' in ident or '_final_test_' in ident:
            stage = 'final_evaluation'
        elif '_spatial_pack_' in ident:
            stage = 'spatial_cache_CPU_only'
        else:
            stage = 'engineering_or_scientific_acceptance'
        if result['status'] != 'COMPLETE':
            stage = 'failed_engineering_attempt_' + stage
        allocation = start['allocation']; gpus = len(allocation['devices'])
        rows.append(dict(task=ident, mode=mode, stage=stage, state=result['status'], wall_seconds=seconds,
            allocated_GPU_count=gpus, allocated_GPU_hours=gpus*seconds/3600,
            reserved_CPU_hours=len(allocation['cpu_ids'])*seconds/3600,
            actual_process_CPU_seconds=None, CPU_reservation_is_not_consumption=True,
            node=start['owner']['node'], start=ref(start_path), result=ref(result_path), definition=ref(path),
            fill_excluded=True, utilization_not_used_as_time_discount=True))
    return rows


def quality_groups(records):
    """Both existing Base cohort definitions; never regroup by ablation outcome."""
    import numpy as np
    rows = []
    for record in records:
        for population in record['science']['rows']:
            receipt = read(population['source']['path'])
            with np.load(receipt['result']['path']) as z:
                baseline = z['Base_per_noise']; selected = z['selected_per_noise']
            delta = (selected-baseline).mean(1)
            for name, quality in [('Base_S0', baseline[:, 0]), ('Base_five_noise_mean', baseline.mean(1))]:
                subtotal = 0.
                for label, mask in [('lt70', quality < 70), ('70to90', (quality >= 70) & (quality < 90)), ('ge90', quality >= 90)]:
                    count = int(mask.sum())
                    contribution = float(delta[mask].sum()/len(delta)); subtotal += contribution
                    rows.append(dict(mode=record['mode'], population=population['population'],
                        stratifier=name, quality_group=label, scenes=count,
                        Base_mean5=float(baseline[mask].mean()) if count else None,
                        selected_mean5=float(selected[mask].mean()) if count else None,
                        within_group_delta=float(delta[mask].mean()) if count else None,
                        population_delta_contribution=contribution,
                        harmful_fraction=float((delta[mask] < -1e-8).mean()) if count else None,
                        source=population['source']))
                assert abs(subtotal-population['relative_to_Base']['delta']) < 1e-8
    save(ROOT / 'analysis/BASE_QUALITY_GROUPS_V2.json', dict(status='PASS_BOTH_FIXED_BASE_COHORT_DEFINITIONS',
        time=stamp(), rows=rows, thresholds=[70, 90], grouping_uses_original_Base_only=True,
        selected_scores_always_five_noise_mean=True, no_model_selection_or_training_change=True))
    return rows


def main():
    records = []
    for mode in ['NO_DINO', 'REUSE_RCD']:
        accept_path = ROOT / 'acceptance' / (mode + '_MODEL_V1.json')
        a = read(accept_path)
        assert a['status'] == 'PASS_VISUAL_F_FULL_SCIENTIFIC_AND_COURSE_ACCEPTANCE'
        raw_path = ROOT / 'deployment_v1' / ('VIS_' + mode) / 'ACCEPTANCE.json'
        d = read(raw_path)
        assert d['status'] == 'PASS_AMENDED_RAW_E2E_AND_TRUE_EPDMS'
        assert len(d['replicas']) == 16 and d['record']['scenes'] == 128
        assert d['no_DINO_execution'] and d['single_original_visual_forward_per_request']
        records.append(dict(mode=mode, science=a, science_source=ref(accept_path), raw=d, raw_source=ref(raw_path)))
    rows = ledger()
    groups = quality_groups(records)
    flop_path = ROOT / 'costs/F_LOGICAL_FLOPS_REVIEW_V1.json'
    flop_review = read(flop_path)
    assert flop_review['status'] == 'PASS_DECLARED_SHORT_PROBE_ARITHMETIC_COVERAGE_AND_SHAPE_EXTRAPOLATION'
    flops = {r['mode']: r for r in flop_review['rows']}
    costs = dict(status='PASS_VISUAL_ABLATION_ACTUAL_TASK_COST_LEDGER', time=stamp(), rows=rows,
        per_mode={mode: dict(allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in rows if r['mode'] == mode),
            reserved_CPU_hours=sum(r['reserved_CPU_hours'] for r in rows if r['mode'] == mode)) for mode in ['NO_DINO', 'REUSE_RCD', 'SHARED_PACK']},
        shared_existing_A_feedback_expert_and_native_pretraining_costs_not_zero=True,
        raw_and_engineering_costs_not_counted_as_F_training=True,
        measured_whole_project_pretraining_cost_unknown=True,
        parallel_wall_times_not_summed_as_end_to_end_elapsed=True,
        reviewed_failures=ref(ROOT / 'resources/REVIEWED_FAILURES_V1.json'),
        F_model_logical_FLOPs_review=ref(flop_path),
        failed_attempt_allocations_retained_as_engineering=True)
    save(ROOT / 'costs/FINAL_TASK_LEDGER_V1.json', costs)
    main_cfg = read(B16 / 'resources/NEW_BASELINE.json')
    main_root = Path(main_cfg['scorer']['path']).parent / 'evaluation'
    core = [read(main_root / p / 'COMPLETE.json')['ePDMS'] for p in ['TRAIN', 'TUNE', 'TEST']]
    result_rows = [['正式K32主方法', *[f'{v:.4f}' for v in core], '—', '—', '保留独立DINO场景证据']]
    population = []; training = []; performance = []
    for r in records:
        a = r['science']; bypop = {x['population']: x for x in a['rows']}; test = bypop['TEST']
        lo, hi = test['relative_to_core']['session_bootstrap_95pct']
        label = '无额外DINO场景输入' if r['mode'] == 'NO_DINO' else '复用原驾驶视觉＋小型适配'
        result_rows.append([label, *[f'{bypop[p]["ePDMS"]:.4f}' for p in ['TRAIN', 'TUNE', 'TEST']],
            f'{test["relative_to_Base"]["delta"]:+.4f}', f'{test["relative_to_core"]["delta"]:+.4f}',
            f'[{lo:+.4f}, {hi:+.4f}]'])
        for p in a['rows']:
            population.append([label, p['population'], p['scenes'], a['chosen_epoch'],
                f'{p["ePDMS"]:.4f}', f'{p["intervention_fraction"]*100:.2f}%',
                f'{p["choice_changed_vs_core_fraction"]*100:.2f}%'])
        c = a['full_course']
        task_costs = [t for t in rows if t['mode'] == r['mode'] and t['stage'] == 'F_training']
        assert len(task_costs) == 1 and task_costs[0]['state'] == 'COMPLETE'
        training.append([label, c['updates'], c['valid_exposures'], c['executed_exposures'],
            f'{c["nominal_trainable_parameters"]/1e6:.4f}', f'{c["F_resident_parameters"]/1e6:.4f}',
            f'{c["new_adapter_parameters"]/1e6:.4f}', f'{c["wall_seconds"]/3600:.4f}',
            f'{task_costs[0]["allocated_GPU_hours"]:.4f}', f'{c["allocated_GPU_hours"]:.4f}',
            f'{c["peak_GPU_allocated_bytes"]/2**30:.3f}',
            f'{flops[r["mode"]]["F_course_model_algorithmic_PFLOPs"]:.4f}'])
        d = r['raw']['record']
        performance.append([label, f'{d["latency_ms"]["P50"]:.2f}', f'{d["latency_ms"]["P95"]:.2f}',
            f'{d["P50_difference_vs_Base_ms"]:+.2f}', f'{d["P50_difference_vs_new_main_ms"]:+.2f}',
            f'{d["P50_factor_vs_Base"]:.3f}', f'{d["peak_allocated_GiB"]:.3f}', d['maximum_true_PDMS_difference']])
    block = '<section id="visual-scene-ablation"><h2>选择阶段需要什么场景证据？</h2>'
    block += '<p>候选库、原驾驶模型和三步行为摘要全部保持正式K32主配置不变，仅改变评分器额外读取的场景信息。两组都从同一原生Nav1评分初始化重新训练四轮，以全部E0—E4完整TUNE选权重，再独立评价TRAIN／TEST；没有重训辅助行为模型，也没有用TEST选epoch。</p>'
    block += table(['配置', 'TRAIN', 'TUNE', 'TEST', '相对Base', '相对主方法', '说明／会话95%区间'], result_rows, left=(0, 6))
    bymode = {r['mode']: {p['population']: p for p in r['science']['rows']} for r in records}
    no = bymode['NO_DINO']['TEST']; reuse = bymode['REUSE_RCD']['TEST']
    if no['ePDMS'] < core[2] and reuse['ePDMS'] < core[2]:
        block += '<p>两组重新训练后都低于主方法：仅保留候选摘要和车辆状态还不足以完成同等质量的选择；复用原驾驶视觉在本次适配和四轮预算下追回了部分差距，仍未替代独立DINO分支。差距在TRAIN、TUNE、TEST均存在，更像是当前读取与学习方案的整体差异，不能仅用测试泛化或观测缺失解释。这里验证的是两套具体可部署方案，不证明原视觉特征永远无法胜任评分。</p>'
    block += '<p class="note">共同库为D48／K32／λ1、2386个配对来源，Oracle按身份不变。无DINO组只是不再额外读取该场景分支，候选摘要仍来自读过图像的原驾驶模型，不能称完全无视觉。复用视觉组新增81.4336万适配参数；它与DINO方案存在接口、适配和有效容量差异，不能把结果全部归因于某个主干缺少信息。每组一个训练种子，会话区间不代替训练重复。</p>'
    block += '<details><summary>具体输入、训练和完整TUNE曲线</summary><p>无DINO组在训练及部署均用16×256固定零场景Token。复用组读取当前前视InternViT末层、pixel-shuffle及语言投影之前的9×1024×1024原始patch Token；每裁块32×32网格按固定4×4单元平均为8×8，再用LN／1024→256投影、位置与16个查询的一层交叉注意力汇聚到16×256。主干冻结，适配器与原F交互、六分项头联合训练。车辆状态、候选联合评分、原G五步及S0场景固定选择协议不变，混合策略EC逐组重新聚合。</p>'
    block += table(['配置', '集合', '场景', '选中epoch', 'ePDMS', '干预覆盖', '选择不同于主方法'], population, left=(0,))
    for r in records:
        block += '<p>' + html.escape(r['mode']) + '</p>' + table(['epoch', '完整TUNE ePDMS'],
            [[x['epoch'], f'{x["ePDMS"]:.5f}'] for x in r['science']['all_five_TUNE_epochs']])
    block += '</details><details><summary>训练成本、实际更新与复用边界</summary>'
    block += table(['配置', '更新步数', '有效曝光', '含填充曝光', '名义更新参数M', 'F总驻留参数M', '新增适配M', 'F启动器墙钟h', 'F分配GPU-h', 'F内核GPU-h', '单卡峰值GiB', 'F课程估算PFLOPs'], training, left=(0,))
    block += '<p>上述为完整四轮F课程，不包含共享原G、A、专家构建、历史真实反馈、CPU缓存打包或最终评价。F分配GPU-h按公开任务STARTED至result的实际卡数×时间；内核项另列，不将加载和收尾差额抹去。总驻留量指实际F训练进程的神经模块，不把离线骨干或缓存误计为当前可更新参数。两组均选E4，权重训练前缀等于完整四轮。实际权重变化、首批非零梯度和任务分账见证据；固定零输入导致部分梯度恒零，名义参数量不等于有效容量。CPU记录为可核验下界，预留核时另列。FLOPs由DSW短程同形前向、反向及优化器计数，按实际16卡／5364步外推，另加各rank冻结候选位置编码准备；MAC记2，标量和融合注意力采用声明估算。它不是硬件指令精确值，不包含通信、I/O、全TRAIN损失尺度预计算或原G／A／视觉预训练，不含填充；不套用主方法F数值。外部预训练与已有缓存原始成本不宣称为零。一次完整验证因多进程进度记录冲突退出，训练权重未重训；新版本只修复进度汇总，经过2176例不等长16卡分片检查后接续评价。原失败任务、输出与成本均保留并单列。</p></details>'
    block += '<details><summary>128原图场景的独立端到端性能</summary><p>每请求从原JPEG及车辆状态重新计算，batch1、32次暖机、五次计时重复；同型号16卡独立复本，主值预先固定card0。无DINO组在线不加载或执行DINO；复用组只取原驾驶视觉同次前向，不重复编码图像。联合评分33候选，只执行一次所选原G五步；三步辅助结果不作原G前缀。分段区间和重叠单独保存，不将分段相加冒充端到端时延。</p>'
    block += table(['配置', 'P50 ms', 'P95 ms', '相对Base ms', '相对主方法 ms', '相对Base倍数', '峰值GiB', '最大真实分差'], performance, left=(0,))
    block += '</details><details><summary>完整来源、误伤与成本复核入口</summary><pre>'
    block += html.escape(json.dumps(dict(records=[dict(mode=r['mode'], science=r['science_source'], raw=r['raw_source']) for r in records], costs=ref(ROOT / 'costs/FINAL_TASK_LEDGER_V1.json')), ensure_ascii=False, indent=2))
    block += '</pre><p>高分组分别按原Base的S0与五噪声均分定义，不能混为一组；下表始终报告所选策略的五噪声均分及相对原Base的变化。分组不依赖本次模型成绩，阈值沿用70／90。</p>'
    block += table(['配置', '集合', 'Base分组依据', '质量组', '场景', 'Base均分', '选择均分', '组内变化', '全量贡献', '组内掉分比例'],
        [[g['mode'], g['population'], g['stratifier'], g['quality_group'], g['scenes'],
          f'{g["Base_mean5"]:.4f}' if g['scenes'] else '—',
          f'{g["selected_mean5"]:.4f}' if g['scenes'] else '—',
          f'{g["within_group_delta"]:+.4f}' if g['scenes'] else '—',
          f'{g["population_delta_contribution"]:+.4f}',
          f'{g["harmful_fraction"]*100:.2f}%' if g['scenes'] else '—'] for g in groups], left=(0, 2))
    block += '<p>源科学验收还包含五噪声成绩、各候选频率、实际权重更新和会话配对区间。此前“视觉消融取消”是旧决定；本节为用户后来明确恢复的两个独立F对照。</p></details></section>'
    report = W / 'doc/work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html'
    original = report.read_text(); assert 'id="visual-scene-ablation"' not in original
    anchor = '<section id="repeat"'; assert original.count(anchor) == 1
    nav = '<a href="#repeat">'; assert original.count(nav) == 1
    nav_add = '<a href="#visual-scene-ablation">选择阶段场景证据</a>'
    updated = original.replace(anchor, block+anchor, 1).replace(nav, nav_add+nav, 1)
    assert updated.replace(block, '', 1).replace(nav_add, '', 1) == original
    folder = ROOT / 'analysis/report_v1'; folder.mkdir(parents=True, exist_ok=False)
    old = folder / 'REPORT_BEFORE.html'; old.write_bytes(report.read_bytes())
    staged = folder / 'ablation_comprehensive_with_visual.html'; staged.write_text(updated)
    save(folder / 'STAGED.json', dict(status='STAGED_VISUAL_REPORT_REQUIRES_INDEPENDENT_QA', time=stamp(),
        report=ref(report), backup=ref(old), staged=ref(staged), block=block, nav_add=nav_add,
        evidence=[dict(mode=r['mode'], science=r['science_source'], raw=r['raw_source']) for r in records],
        costs=ref(ROOT / 'costs/FINAL_TASK_LEDGER_V1.json')))
    print('VISUAL_COMPLETE_COST_AND_REPORT_STAGED', flush=True)


if __name__ == '__main__':
    main()
