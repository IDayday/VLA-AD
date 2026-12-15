"""Clarify launch-window versus loop GPU-hours; change no measured values."""
from vis_common_v1 import *


def main():
    old = read(ROOT / 'acceptance/FINAL_DELIVERY_V1.json')
    report = Path(old['report']['path'])
    assert ref(report) == old['report']
    original = report.read_text()
    before = 'F内核GPU-h'
    after = 'F启动器估算GPU-h'
    assert original.count(before) == 1
    text = original.replace(before, after, 1)
    before_note = '内核项另列，不将加载和收尾差额抹去。'
    after_note = '启动器估算项按F进程完整启动窗口×16计算，包含该窗口内准备、训练及保存，不等同训练循环卡时；不将加载和收尾差额抹去。'
    assert text.count(before_note) == 1
    text = text.replace(before_note, after_note, 1)
    loops = []
    for mode in ['NO_DINO', 'REUSE_RCD']:
        course = read(ROOT / 'acceptance' / (mode + '_MODEL_V1.json'))['full_course']
        loops.append(dict(mode=mode, seconds=course['training_loop_wall_seconds'],
            GPU_hours=16*course['training_loop_wall_seconds']/3600))
    added = ('两组实际训练循环墙钟依次为' + '／'.join(f'{r["seconds"]:.6f}秒' for r in loops) +
        '，对应循环设备时间' + '／'.join(f'{r["GPU_hours"]:.6f}GPU-h' for r in loops) + '。')
    text = text.replace(after_note, after_note + added, 1)
    assert text.replace(after, before, 1).replace(after_note + added, before_note, 1) == original
    folder = ROOT / 'analysis/report_v2'; folder.mkdir(exist_ok=False)
    backup = folder / 'REPORT_BEFORE_COST_LABEL.html'; backup.write_bytes(report.read_bytes())
    candidate = folder / 'ablation_comprehensive_cost_labels.html'; candidate.write_text(text)
    assert ref(report) == old['report']
    temp = report.with_name(report.name + '.cost-label.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(text); os.replace(temp, report)
    save(ROOT / 'acceptance/FINAL_DELIVERY_V2.json', dict(old,
        time=stamp(), report=ref(report),
        previous_delivery=ref(ROOT / 'acceptance/FINAL_DELIVERY_V1.json'),
        previous_report_snapshot=ref(backup), precise_cost_label_QA=True,
        launched_window_not_training_loop=True, actual_training_loops=loops,
        scientific_weights_metrics_and_allocated_costs_unchanged=True))
    print('VISUAL_REPORT_COST_WINDOW_LABELS_CLARIFIED', flush=True)


if __name__ == '__main__':
    main()
