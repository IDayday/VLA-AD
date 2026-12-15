"""Publish the eight matched official NavSafe results and their evidence."""

import csv
from html import escape
import os
from pathlib import Path

from campaign import BATCH, LEDGER, MODELS, NS, PROJECT, RECORDS, ROOT, SEED, atomic, read


LABELS = {
    'g1': 'GD1', 'g2': 'GA1', 'g5': 'GD2', 'g2v2': 'GA2',
    'g5-inertial': 'GD2-EC', 'g2v2-inertial': 'GA2-EC',
    'ncoc-e7': 'base（nCOC）', 'edge': 'base (Alpamayo 2 Edge)',
}
REPORT = PROJECT / 'doc/work-output/1214-navsafe-eight-fast'
DRIVOR_RESULTS = BATCH / 'records/main-results.json'
BASELINE_RESULTS = BATCH / 'records/benchmark-scorecard-20261122.csv'
HEADERS = ('模型', '权重', 'NAVTEST v1 PDMS', 'NAVTEST v2 ePDMS', 'NAVHARD 两阶段 ePDMS（阶段 1 / 2）',
           'HUGSIM HD-Score / PDMS', 'AlpaSim Scene Score / 责任事故间距 km', 'NavSafe 驾驶分 / 成功率')


def link(file, label):
    path = Path(file)
    assert path.is_file(), path
    return f'<a href="{escape(os.path.relpath(path, REPORT), quote=True)}">{escape(label)}</a>'


def benchmark_columns():
    d = read(DRIVOR_RESULTS)
    assert (d['status'], d['seed']) == ('PASS', SEED)
    columns = {}
    for key in LABELS:
        group, inertial, _ = key.partition('-inertial')
        if group not in d['selected']:
            continue
        if inertial:
            selected = d['inertial']['groups'][group]
            test = selected['reranked']
            scores = d['inertial']['benchmarks'][group]
        else:
            selected = test = d['selected'][group]
            scores = d['benchmarks'][group]
        hard, hug, alpa = (scores[k] for k in ('navhard', 'hugsim', 'alpasim'))
        for r, coverage in zip((hard, hug, alpa), (5912, 436, 875)):
            assert (r['status'], r['seed'], r['coverage'], r['epoch'], r['checkpoint_sha256']) == (
                'PASS', SEED, coverage, selected['epoch'], selected['checkpoint_sha256'])
        columns[key] = (f"E{selected['epoch']}", f"{test['pdms']:.2f}", f"{test['epdms']:.2f}",
                        f"{hard['value']:.2f}（{hard['stage1']:.2f} / {hard['stage2']:.2f}）",
                        f"{hug['scores']['hdscore']:.4f} / {hug['scores']['pdms']:.4f}",
                        f"{alpa['scores']['Scene Score (0-1)']:.4f} / {alpa['scores']['At-fault Incident Distance (km)']:.4f}")
    baseline_names = {'新版 nCoC': ('ncoc-e7', 'E7'), '原始 Alpamayo 2 Edge': ('edge', '原权重')}
    with BASELINE_RESULTS.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['model'] not in baseline_names:
                continue
            key, weight = baseline_names[row['model']]
            assert all(row[f'{kind}_seed'] == str(SEED) for kind in ('NAVTEST', 'NAVHARD', 'HUGSIM', 'AlpaSim'))
            assert all(row[f'{kind}_status'] == '已验收' for kind in ('NAVHARD', 'HUGSIM', 'AlpaSim'))
            pdms, epdms, two_stage, first, second, hd, hp, scene, distance = (float(row[k]) for k in (
                'NAVTEST_PDMS_v1', 'NAVTEST_ePDMS_v2_single_stage', 'NAVHARD_ePDMS_v2_two_stage',
                'NAVHARD_stage1', 'NAVHARD_stage2', 'HUGSIM_HD_Score', 'HUGSIM_PDMS',
                'AlpaSim_Scene_Score_0_1', 'AlpaSim_At_fault_Incident_Distance_km'))
            columns[key] = (weight, f'{pdms:.2f}', f'{epdms:.2f}', f'{two_stage:.2f}（{first:.2f} / {second:.2f}）',
                            f'{hd:.4f} / {hp:.4f}', f'{scene:.4f} / {distance:.4f}')
    assert set(columns) == set(LABELS)
    return columns


def main():
    watch = read(RECORDS / 'watch.json')
    assert watch['complete'] and not watch['alerts']
    ledger = read(LEDGER)
    resume_path = RECORDS / 'edge-resume-submission.json'
    if resume_path.is_file():
        resume = read(resume_path)
        assert resume['original'] == ledger['jobs']['edge']['id']
        ledger['jobs']['edge'] = dict(resume, layout='2/2/1 → 4/4/1')
    results = {}
    for model, row in ledger['jobs'].items():
        state = watch['results'][model]
        if state['status'] == 'PAUSED':
            assert model == 'edge'
            proof = read(Path(state['pause_receipt']))
            assert proof['status'] == 'PAUSED' and proof['total'] == 280
            results[model] = dict(status='PAUSED', receipt=state['pause_receipt'],
                                  completed=proof['completed'], manifest=proof['manifest'],
                                  layout=row['layout'], task=row['id'])
            continue
        output = Path(row['output'])
        r = read(output / 'accepted.json')
        assert (r['status'], r['model'], r['seed'], r['summary']['scored']) == ('PASS', model, SEED, 280)
        r.pop('performance', None)
        results[model] = dict(r, receipt=str(output / 'accepted.json'), layout=row['layout'],
                              task=row['id'], node=watch['results'][model].get('node'))
    assert set(results) == set(MODELS)
    REPORT.mkdir(parents=True, exist_ok=True)
    ranked = sorted((m for m in results if results[m]['status'] == 'PASS'),
                    key=lambda m: results[m]['summary']['driving_score_mean'], reverse=True)
    paused = [m for m in results if results[m]['status'] == 'PAUSED']
    leader = ranked[0]
    leader_score = results[leader]['summary']['driving_score_mean']
    coverage = f'{len(ranked)} 组通过完整 280 场验收。'
    if paused:
        coverage += f"原始 2 Edge 已保存 {results['edge']['completed']}/280 场后暂停。"
    rows = []
    csv_path = REPORT / 'navsafe-20261122.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'status', 'seed', 'driving_score', 'success_rate', 'scored', 'wall_seconds', 'layout', 'receipt'])
        for name in LABELS:
            r = results[name]
            if r['status'] == 'PAUSED':
                writer.writerow([LABELS[name], 'PAUSED', SEED, '', '', r['completed'], '', r['layout'], r['receipt']])
                rows.append(f"<tr><th scope='row'>{escape(LABELS[name])}</th><td>—</td><td>—</td>"
                            f"<td>{r['completed']}/280 暂停</td><td>{r['layout']}</td>"
                            f"<td>{link(r['receipt'], '暂停')} · {link(r['manifest'], '续跑清单')}</td></tr>")
                continue
            score = r['summary']
            writer.writerow([LABELS[name], 'PASS', SEED, score['driving_score_mean'], score['success_rate'], score['scored'],
                             r['seconds'], r['layout'], r['receipt']])
            rows.append(f"<tr><th scope='row'>{escape(LABELS[name])}</th><td>{score['driving_score_mean']:.4f}</td>"
                        f"<td>{score['success_rate']:.2%}</td><td>{score['scored']}/280</td>"
                        f"<td>{r['layout']}</td><td>{link(r['receipt'], '验收')} · "
                        f"{link(Path(r['output'])/'report.json', '逐场')}</td></tr>")
    board = []
    for model, columns in benchmark_columns().items():
        result = results[model]
        if result['status'] == 'PASS':
            s = result['summary']
            safe = f"{s['driving_score_mean']:.2f} / {s['success_rate']:.2%}"
        else:
            safe = f"{result['completed']}/280 已保存"
        board.append((LABELS[model], *columns, safe))
    board_path = REPORT / 'benchmark-20261122.csv'
    with board_path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        writer.writerows(board)
    board_head = ''.join(f'<th scope="col">{escape(cell)}</th>' for cell in HEADERS)
    board_rows = ''.join(f'<tr><th scope="row">{escape(row[0])}</th>'
                         + ''.join(f'<td>{escape(cell)}</td>' for cell in row[1:]) + '</tr>' for row in board)
    paired = []
    for model in ('g5', 'g2v2'):
        a, b = (results[key]['summary'] for key in (model, model+'-inertial'))
        ds = b['driving_score_mean'] - a['driving_score_mean']
        sr = 100 * (b['success_rate'] - a['success_rate'])
        paired.append(f'<li>{LABELS[model]} 的 Driving Score 变化 {ds:+.4f}，成功率变化 {sr:+.2f} 个百分点。</li>')
    continuation = ''
    if resume_path.is_file():
        merged = Path(results['edge']['output'])
        continuation = (f'<p>原始 2 Edge 的 128 场和 152 场分别使用 2/2/1 和 4/4/1。'
                        f'官方汇总对合并后的 280 场计分。{link(merged / "coverage.json", "合并覆盖清单")}</p>')
    text = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alpamayo 2 Edge 跨基准预实验与基线</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f4f7fa;color:#17263a;font:16px/1.7 system-ui,sans-serif}}
a{{color:#155f76}} nav{{position:fixed;left:max(1rem,calc((100vw - 1250px)/2));top:4rem;width:10rem}}
nav a{{display:block;padding:.4rem 0}} main{{max-width:1240px;margin:auto;padding:3rem 2rem 5rem 12rem}}
h1{{margin:0;line-height:1.15;font-size:clamp(1.9rem,4vw,3.2rem)}} .meta{{color:#4e6576}}
.table{{overflow:auto;background:#fff;border:1px solid #dfebf0;border-radius:14px}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}}
th,td{{padding:.7rem .8rem;text-align:center;border-bottom:1px solid #e8edf1}}
th:first-child{{text-align:left}} thead{{background:#e5eff4}} thead th{{white-space:normal}}
section{{scroll-margin-top:1em}} summary{{cursor:pointer;font-weight:650}}
@media(max-width:760px){{nav{{position:static;width:auto;padding:1rem}}nav a{{display:inline;margin-right:.7rem}}main{{padding:1rem 1rem 4rem}}}}
</style></head><body><nav aria-label="目录"><a href="#scores">全量成绩</a><a href="#inertial">惯性重排</a><a href="#method">复核入口</a></nav>
<main><h1>Alpamayo 2 Edge 跨基准预实验与基线</h1><p class="meta">主种子 {SEED} · 新版 NavSafe 官方 280 场 · 通用 fast 入口 · Harmonizer 开启</p>
<p><strong>GD1、GA1、GD2、GA2、GD2-EC、GA2-EC 均为预实验。</strong>这六组使用历史自划的 84,225 场训练，两个 base 模型是历史基线。<a href="../../../1214-ga-full-navtrain/PLAN.md">完整 NAVTRAIN 正式实验计划</a></p>
<p>{coverage}已验收配置中，{escape(LABELS[leader])} 的 Driving Score 最高，为 <strong>{leader_score:.4f}</strong>。</p>
<section id="scores"><h2>跨基准成绩</h2>
<div class="table"><table><thead><tr>{board_head}</tr></thead><tbody>{board_rows}</tbody></table></div>
<p>全部列使用主种子 {SEED}。NavSafe 驾驶分为逐场驾驶得分的平均值，成功率为通过官方成功判定的场景比例。{link(board_path, '跨基准成绩 CSV')}</p>
<details><summary>展开 NavSafe 验收与并发配置</summary>
<p>全部配置沿用官方闭环终止规则和新版让行豁免，旧协议成绩作废。</p>
<div class="table"><table><thead><tr><th scope="col">模型</th><th scope="col">驾驶分</th><th scope="col">成功率</th><th scope="col">计分覆盖</th><th scope="col">每卡闭环 / 渲染器 / 模型</th><th scope="col">证据</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details></section>
<section id="inertial"><h2>惯性重排同权重对照</h2><ul>{''.join(paired)}</ul></section>
<section id="method"><h2>复核入口</h2><details><summary>展开运行协议与复核文件</summary>
<p>每项独占单节点 16 卡。任务包的外部驱动负责相机预处理、模型及选轨，发布入口负责场景调度、闭环、Harmonizer 和官方评分。惯性重排读取同一场景此前实际发出的计划。</p>
{continuation}
<ul><li>{link(ROOT/'PLAN.md','执行方案')}</li><li>{link(LEDGER,'任务与优先级')}</li>
<li>{link(NS/'DRIVER.md','通用驱动规范')}</li><li>{link(csv_path,'完整成绩 CSV')}</li>
<li>{link(DRIVOR_RESULTS, '六组动作头的跨基准回执索引')} · {link(BASELINE_RESULTS, '两组基线的 NAVSIM、HUGSIM、AlpaSim 来源')}</li>
<li>{link(RECORDS/'legacy-navsafe-supersession.json','历史口径作废记载')}</li></ul></details></section></main></body></html>'''
    (REPORT / 'report.html').write_text(text, encoding='utf-8')
    atomic(RECORDS / 'results.json', {'status': 'PASS', 'seed': SEED, 'models': results, 'ranked': ranked})
    print(REPORT / 'report.html')


if __name__ == '__main__':
    main()
