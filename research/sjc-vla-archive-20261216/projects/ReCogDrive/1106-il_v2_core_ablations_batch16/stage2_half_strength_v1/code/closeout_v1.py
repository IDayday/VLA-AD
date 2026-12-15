"""Verify additive acceptance chains and close only Batch16's authorized scope."""
from half_common_v1 import *


def main():
    r, h = B16, ROOT
    n = r / 'stage2_native_posttraining_v1'
    s = r / 'stage2_paper_supplement_v1'
    now = datetime.datetime.now(datetime.timezone.utc)
    old_path = s / 'resources/COMPREHENSIVE_DELIVERY_ACCEPTANCE_V1.json'
    native_path = n / 'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json'
    half_path = h / 'acceptance/HALF_STRENGTH_AND_COMBINED_REPORT_ACCEPTANCE_V1.json'
    old, native, half = read(old_path), read(native_path), read(half_path)
    assert old['status'] == 'PASS_B16_TWO_STAGE_COMPLETE_COMPREHENSIVE_DELIVERY'
    assert native['status'] == 'PASS_NATIVE_SIX_LOGICAL_GROUPS_EIGHT_DECLARED_RUNS_AND_COMBINED_REPORT'
    assert half['status'] == 'PASS_S225_FULL_WORKFLOW_AND_COMBINED_REPORT'
    assert ref(half['report']['path']) == half['report']
    assert half['earlier_sections_and_figures_byte_preserved']
    assert native['previous_accepted_sections_and_figures_preserved_exactly']
    assert half['previous_accepted_report'] == native['report']
    assert ref(half['previous_report_archive']['path'])['sha256'] == native['report']['sha256']
    assert ref(n / 'source_audit/prior_accepted_report/ablation_comprehensive.html')['sha256'] == old['report']['sha256']
    baseline = read(r / 'resources/NEW_BASELINE.json')
    assert baseline['TEST'] == 91.03649903172263 and baseline['dose'] == 1.
    assert baseline['native_alpha'] == 2. and baseline['K'] == 32
    detailed_path = W / '1106-il_v2_k32_cross_benchmark_evaluation/resources/DETAILED_REPORT_ACCEPTANCE_V6.json'
    detailed = read(detailed_path)
    assert ref(detailed['report']['path']) == detailed['report']
    b17_root = W / '1106-il_v2_expert_commonality_batch17/stage4_lowdim_grid/acceptance'
    b17_science = b17_root / 'STAGE4_COMPLETE.json'
    b17_presentation = b17_root / 'STAGE4_REPORT_PRESENTATION_V2.json'
    b17 = read(b17_presentation)
    assert ref(b17['report']['path']) == b17['report']
    assert ref(b17['previous_report_backup']['path'])['sha256'] == read(b17_science)['report']['sha256']
    for key in ['scientific_stage4_acceptance_preserved', 'presentation_numeric_and_structure_checks', 'visual_review']:
        assert ref(b17[key]['path']) == b17[key]
    public = read(s / 'resources/shared_public_observer_v2/LIVE.json')
    tasks = [t for t in public['tasks'] if t['group'] == 'b16_s225_half_strength_v1']
    assert len(tasks) == 26 and all(t['status'] == 'COMPLETE' for t in tasks)
    age = (now - datetime.datetime.fromisoformat(public['time'])).total_seconds()
    assert age < 180 and Path('/proc', str(public['pid'])).exists()
    receipt = dict(status='PASS_BATCH16_FULL_AUTHORIZED_SCOPE_INCLUDING_NATIVE_POSTTRAINING_AND_HALF_STRENGTH',
                   time=now.isoformat(), report=half['report'],
                   original_comprehensive_scope=ref(old_path),
                   native_six_families_eight_runs=ref(native_path), half_strength_scope=ref(half_path),
                   main_baseline_unchanged=ref(r / 'resources/NEW_BASELINE.json'),
                   main_reproduction_report_unchanged=ref(detailed_path),
                   separate_batch17_stage4_science=ref(b17_science),
                   separate_batch17_latest_presentation=ref(b17_presentation),
                   half_task_count=26, half_all_queue_complete_and_scientifically_accepted=True,
                   final_public_snapshot=public['time'], public_snapshot_age_seconds=age,
                   public_observer_handle=19097, public_observer_PID=public['pid'],
                   original_six_nodes_retained=True, public_workers_and_other_tasks_untouched=True,
                   retired_temporary_four_not_reused=True, no_new_experiments_added_at_closeout=True,
                   prior_results_and_report_versions_preserved=True,
                   obsolete_engineering_wait_gates_not_unblocked=True, validation_code=ref(__file__))
    final_path = r / 'resources/BATCH16_FINAL_DELIVERY_V2.json'
    assert not final_path.exists()
    final_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    scope_path = r / 'resources/OPEN_S225_EXTRA_SCOPE_V1.json'
    scope = read(scope_path)
    scope.update(status='COMPLETE_HALF_STRENGTH_FULL_WORKFLOW_AND_REPORT',
                 acceptance=ref(half_path), final_delivery=ref(final_path), last_updated=now.isoformat())
    scope['report_preparation'].update(prepared_not_run=False, executed_and_independently_accepted=True)
    scope_path.write_text(json.dumps(scope, ensure_ascii=False, indent=2) + '\n')
    monitor_path = s / 'resources/ACTIVE_FOREGROUND_MONITORS_V1.json'
    monitor = read(monitor_path)
    monitor.update(handles=[['Single read-only public observer retained; shared with other work', 19097]],
                   primary_model_wait_handle=19097, half_strength_watch_handle=None, updated=now.isoformat(),
                   all_batch16_authorized_computation_and_report_accepted=True)
    monitor['naturally_completed_scope_monitors'] = sorted(set(monitor.get('naturally_completed_scope_monitors', []) + [60580]))
    monitor_path.write_text(json.dumps(monitor, ensure_ascii=False, indent=2) + '\n')
    summary = ('半力度λ0.5／有效α1与正式λ1／α2主配置匹配seed20261027与完整工作流；'
               'TRAIN93.5968／TUNE93.2114／TEST90.4435，TEST相对主方法−0.5930，'
               '会话95%区间[−0.8850,−0.2820]。TEST Oracle92.7944对主94.8970。'
               '原高分组减轻损伤贡献+0.1684，原失败组损失−0.7453，中间组−0.0161。'
               '一个训练seed不代替训练波动复验，正式主配置保持冻结。')
    with (r / 'PLAN.md').open('a') as f:
        f.write('\n### ' + now.isoformat() + ' S2-25及本批全部授权范围已验收\n' + summary + '\n'
                '全26项公共任务均COMPLETE，科学接受、实际图像查看与报告独立QA全部通过。'
                'S2-25已并入同一综合报告，所有旧正文与图像保持；总接受为'
                '`resources/BATCH16_FINAL_DELIVERY_V2.json`。本批不再新增实验；节点、worker与共享队列保留，其他任务不变。\n')
    for path in [h / 'CURRENT_HANDOFF.md', r / 'CURRENT_HANDOFF.md']:
        with path.open('a') as f:
            f.write('\n## ' + now.isoformat() + ' 本批完整收尾\n' + summary + '\n'
                    '- 正式综合报告已晋升并验收，SHA ' + half['report']['sha256'] + '。总接受：resources/BATCH16_FINAL_DELIVERY_V2.json。\n'
                    '- 原STAGED_V1保留，half_interpretation_v1仅按已验收分组数据增加解释并生成STAGED_V2；最终QA使用V2，新PNG已实际view_image。\n'
                    '- 第17批科学接受及其展示V2均已核实，不能用旧展示SHA误判当前版本。其报告未被本次修改。\n'
                    '- H监控60580已完成并自然exit0；公共只读监控19097保留，新快照新鲜。原6节点/启动器/队列保留，用户其他工作可共享；不独占、不干预。\n'
                    '- 当前scope完成，可完成goal；不要恢复旧native撤销门后的工程等待任务。\n')
    with (W / 'doc/研究导航.md').open('a') as f:
        f.write('\n2026-11-09，第16批原计划、论文补充、原生后训练六逻辑组／八运行及S2-25半力度追加均完成科学和图形复核，'
                '已并入[综合消融报告](work-output/1106-il_v2_core_ablations_batch16/ablation_comprehensive.html)。'
                '总交付见[最终接受](../1106-il_v2_core_ablations_batch16/resources/BATCH16_FINAL_DELIVERY_V2.json)。'
                '半力度（α1）TEST90.4435，低于冻结1倍主配置（α2）的91.0365；保持主配置。'
                '历史接受与报告版本及第17批交付保留，节点/启动器留给共享队列继续使用。\n')
    print('BATCH16_FULL_SCOPE_DELIVERY_ACCEPTED', final_path, flush=True)


if __name__ == '__main__':
    main()
