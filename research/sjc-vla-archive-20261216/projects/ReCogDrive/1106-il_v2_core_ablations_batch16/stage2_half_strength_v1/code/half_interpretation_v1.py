"""Add observed trade-off interpretation without replacing staged source evidence."""
from half_common_v1 import *


def main():
    prior_path = ROOT / 'acceptance/HALF_REPORT_STAGED_V1.json'
    stage = read(prior_path)
    assert ref(stage['report']['path']) == stage['report']
    data = read(stage['normalized']['path'])
    test = next(r for r in data['populations'] if r['population'] == 'TEST')
    low, middle, high = test['groups']
    assert [g['group'] for g in [low, middle, high]] == ['<70', '[70,90]', '>90']
    text = Path(stage['report']['path']).read_text()
    anchor = '<figure><img alt="S225/half_strength_ordinary_and_oracle"'
    assert text.count(anchor) == 1
    paragraph = ('<p>损失主要来自原IL失败组：其修复增益由'
                 f'{low["main"]["delta_Base"]:.4f}降至{low["half"]["delta_Base"]:.4f}，'
                 f'对总体差值贡献{low["half_minus_main_contribution"]:+.4f}分。'
                 f'原高分组的损伤确实减轻，回收{high["half_minus_main_contribution"]:+.4f}分；'
                 f'加上中间组{middle["half_minus_main_contribution"]:+.4f}分，'
                 f'最终净变化为{test["mean_half_minus_main"]:+.4f}分。'
                 '在这套库和匹配训练下，正常能力保住的分数不足以抵消修复收益的减少；'
                 'Oracle也同步下降，说明不能只把损失归于选择器。该结论限于本次半力度对照。</p>')
    destination = ROOT / 'analysis/report/ablation_comprehensive_with_half_strength_v2.html'
    assert not destination.exists()
    destination.write_text(text.replace(anchor, paragraph + anchor, 1))
    updated = dict(stage, report=ref(destination), prior_staging=ref(prior_path),
                   interpretation_generator=ref(__file__))
    save(ROOT / 'acceptance/HALF_REPORT_STAGED_V2.json', updated)
    print('S225_INTERPRETATION_ADDED_FROM_ACCEPTED_GROUP_VALUES', flush=True)


if __name__ == '__main__':
    main()
