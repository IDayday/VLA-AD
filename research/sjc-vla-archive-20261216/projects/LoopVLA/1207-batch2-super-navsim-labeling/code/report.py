"""Render the three Alpamayo 2 Super study phases from accepted artifacts."""
from collections import Counter
from csv import DictReader
from html import escape
import json
from pathlib import Path
from statistics import median

from report_autovla_comparison import section as comparison_section
from train_autolabel import ROOT as TRAIN_LABELS

TASK = Path(__file__).resolve().parents[1]
PROBE = TASK / 'work/dsw-plan-score'
LABEL = TASK / 'work/dsw-label-validated'
DEST = TASK.parent / 'doc/work-output' / TASK.name / 'report.html'
REF = f'../../../{TASK.name}'
FULL = TASK / 'work/navtest-s20261121'


def read(path):
    return json.loads(path.read_text())


def training_autolabel_section():
    scope_path = TRAIN_LABELS / 'scope.json'
    if not scope_path.is_file():
        return '', ''
    scope = read(scope_path)
    folder = f'{REF}/work/{TRAIN_LABELS.name}'
    result_path = TRAIN_LABELS / 'ACCEPTED.json'
    progress_path = TRAIN_LABELS / 'LIVE.json'
    paused_path = TRAIN_LABELS / 'PAUSED.json'
    handover_path = TRAIN_LABELS / 'dlc-handover/submitted.json'
    prefetch_submission = TRAIN_LABELS / 'dlc-prefetch/submitted.json'
    prefetch_probe = TRAIN_LABELS / 'prefetch-probe/receipt.json'
    fields = {
        'critical_components_analysis': '场景要素分析',
        'ego_vehicle_motion_analysis': '自车运动分析',
        'trajectory_analysis': '轨迹分析',
        'chain_of_causation': '因果链',
    }
    if result_path.is_file():
        result = read(result_path)
        assert result['total'] == scope['total']
        assert result['labeled'] + result['failed'] + result['missing_input'] == scope['total']
        counts = ''.join(
            f"<tr><td>{label}</td><td>{result['fields_nonempty'].get(field, 0):,}</td></tr>"
            for field, label in fields.items()
        )
        run = f'''<p>完成覆盖核验。新增有效标注 {result['new_labeled']:,} 条，生成失败 {result['failed']:,} 条，输入缺失 {result['missing_input']:,} 条。</p>
<table><thead><tr><th>官方字段</th><th>非空样本</th></tr></thead><tbody>{counts}</tbody></table>
<p><a href="{folder}/train-labels.jsonl">逐条训练标签</a> · <a href="{folder}/failed-labels.json">生成失败记录</a> · <a href="{folder}/ACCEPTED.json">全量验收与归档哈希</a></p>'''
        labeled = result['labeled']
    elif progress_path.is_file():
        progress = read(progress_path)
        labeled = progress['labeled']
        if progress['status'] == 'STOPPED' and paused_path.is_file():
            checkpoint = read(paused_path)
            assert checkpoint['labeled'] == labeled
            run = f'''<p>按用户指令暂停，已核对 {checkpoint['checkpoint_shards']:,} 个落盘分片并确认单卡空闲。新增有效标注 {checkpoint['new_labeled']:,} 条，待续跑 {checkpoint['new_pending']:,} 条。</p>
<p><a href="{folder}/PAUSED.json">暂停与续跑位置</a> · <a href="{folder}/paused-chunks.json">分片哈希清单</a> · <a href="{folder}/events.jsonl">监控事件</a></p>'''
        else:
            run = f'''<p>执行监控持续落盘心跳、标注数、失败列表与最近吞吐。<a href="{folder}/LIVE.json">实时状态</a> · <a href="{folder}/events.jsonl">监控事件</a> · <a href="{folder}/worker.log">推理日志</a></p>'''
    else:
        run = '<p>训练子集已冻结。</p>'
        labeled = scope['reused']
    if handover_path.is_file():
        submission = read(handover_path)
        sizes = '、'.join(f"{row['total']:,}" for row in submission['tasks'])
        execution = 'DSW 单卡提交首批标签后，由 DLC 公共池续跑。'
        dlc_note = f'''<p>公共池接续分片为 {sizes} 条，每片申请 {submission['gpus_per_shard']} 张 PPU-ZW810E。任务由可用节点动态领取。<a href="{folder}/dlc-handover/submitted.json">提交回执</a> · <a href="{folder}/dlc-handover/checkpoint.json">冻结分片</a></p>'''
        if not result_path.is_file():
            stage = 'dlc-prefetch' if prefetch_submission.is_file() else 'dlc-handover'
            dlc_progress = TRAIN_LABELS / stage / 'public-watch-progress.json'
            if dlc_progress.is_file():
                current = read(dlc_progress)
                labeled += current['labeled'] + current.get('serial_committed', 0) - current.get('serial_failed', 0)
                dlc_note += f'''<p><a href="{folder}/{stage}/public-watch-progress.json">DLC 标注运行快照</a></p>'''
        if prefetch_probe.is_file():
            probe = read(prefetch_probe)
            n_mismatches = len(probe['mismatches'])
            dlc_note += f'''<p>DSW 对照覆盖 {probe['samples']} 条同场景输入。串行耗时 {probe['serial_seconds']:.1f} 秒，CPU 预取耗时 {probe['prefetch_seconds']:.1f} 秒，吞吐变化 {probe['speedup_pct']:+.1f}%，逐场景标签有 {n_mismatches} 条差异。<a href="{folder}/prefetch-probe/receipt.json">配对计时与一致性回执</a></p>'''
        if prefetch_submission.is_file():
            dlc_note += f'''<p>三个 DLC 分片在校验各自的串行断点后，按原清单接续 CPU 预取。<a href="{folder}/dlc-prefetch/submitted.json">预取续跑回执</a></p>'''
        run += dlc_note
    else:
        execution = '执行环境为 DSW 单张 PPU-ZW810E。'
    return '<a href="#super-train-autolabel">共同 TRAIN 全量标注</a>', f'''<section id="super-train-autolabel">
<h2>发布版 Super · 共同 TRAIN 全量自动标注</h2>
<div class="metrics"><div class="metric">两项目共同 TRAIN<strong>{scope['total']:,}</strong></div>
<div class="metric">本次报告快照的有效标签<strong>{labeled:,}</strong></div></div>
<p>该训练池沿用 600 条配对实验的来源。{scope['ready']:,} 条具备真实 6.4 秒未来及相机输入。
复用 {scope['reused']:,} 条已验收标签，冻结新增 {scope['new_pending']:,} 条。使用发布版 Alpamayo 2 Super、NVIDIA 官方自动标注及固定逐场景种子。{execution}</p>
{run}
<p><a href="{folder}/PLAN.md">执行和验收约定</a> · <a href="{folder}/scope.json">范围与权重指纹</a> ·
<a href="{folder}/manifest.json">全量训练清单</a> · <a href="{folder}/missing-input.json">缺失输入清单</a> ·
<a href="{folder}/reused-labels.jsonl">复用标签</a> · <a href="{REF}/code/watch_train_autolabel.py">DSW 监控入口</a></p></section>'''


def tune_autolabel_section():
    folder = TASK / 'work/tune-full-autolabel'
    scope_path = folder / 'scope.json'
    if not scope_path.is_file():
        return '', ''
    scope = read(scope_path)
    ref = f'{REF}/work/{folder.name}'
    result_path = folder / 'ACCEPTED.json'
    progress_path = folder / 'public-watch-progress.json'
    labels = scope['reused']
    stage = '分片清单已冻结。'
    if (folder / 'submitted.json').is_file():
        stage = f'''<p>公共计算池接续三个 16 卡分片，每卡运行一份模型并预取下一场景。<a href="{ref}/submitted.json">提交回执</a>'''
        if progress_path.is_file():
            stage += f''' · <a href="{ref}/public-watch-progress.json">运行快照</a>'''
            labels += read(progress_path)['labeled']
        stage += '</p>'
    if result_path.is_file():
        result = read(result_path)
        labels = result['labeled']
        assert labels + result['failed'] + result['missing_input'] == scope['total']
        stage += f'''<p>已完成逐 token 覆盖及归档核验。{result['failed']:,} 条生成失败已单独登记，{result['fields_nonempty'].get('chain_of_causation', 0):,} 条因果链非空。<a href="{ref}/tune-labels.jsonl">逐条 TUNE 标签</a> · <a href="{ref}/failed-labels.json">生成失败</a> · <a href="{ref}/ACCEPTED.json">归档验收回执</a></p>'''
    return '<a href="#super-tune-autolabel">TUNE 全量标注</a>', f'''<section id="super-tune-autolabel">
<h2>发布版 Super · TUNE 全量自动标注</h2>
<div class="metrics"><div class="metric">TUNE 样本<strong>{scope['total']:,}</strong></div>
<div class="metric">有效标签<strong>{labels:,}</strong></div></div>
<p>以四帧六槽历史相机和真实 6.4 秒未来轨迹运行 NVIDIA 官方 Auto-labeling。{scope['ready']:,} 条输入齐备，{scope['missing_input']:,} 条缺实测未来轨迹，复用 {scope['reused']:,} 条单卡已验收标签。标签归档在独立的验证切分。</p>
{stage}
<p><a href="{ref}/scope.json">冻结范围与权重</a> · <a href="{ref}/manifest.json">全量清单</a> · <a href="{ref}/missing-input.json">缺失轨迹</a> · <a href="{ref}/reused-labels.jsonl">复用标签</a></p></section>'''


def official_navtrain_archive_section():
    path = TASK / 'work/official-navtrain-autolabel/PUBLISHED.json'
    if not path.is_file():
        return '', ''
    receipt = read(path)
    assert receipt['status'] == 'PASS'
    splits = receipt['coverage']['alpamayo2_super']
    table = ''.join(
        f'<tr><th>{name}</th><td>{s["total"]:,}</td><td>{s["labeled"]:,}</td>'
        f'<td>{s["missing_input"]:,}</td><td>{s["failed"]:,}</td></tr>'
        for name, s in splits.items()
    )
    restored = sum(s['retry_success'] for s in splits.values())
    retries = sum(s['retry_attempted'] for s in splits.values())
    return '<a href="#official-navtrain-archive">官方 NAVTRAIN 标注资产</a>', f'''<section id="official-navtrain-archive">
<h2>团队资产 · 官方 NAVTRAIN CoC</h2>
<p>按 NAVSIM 官方场景过滤及固定日志名单发布。补跑 {receipt['inference']['total']:,} 条，{retries} 条历史生成失败中恢复 {restored} 条。AutoVLA-D 原始发布文件通过旧入口软链访问。</p>
<table><thead><tr><th>官方切分</th><th>场景</th><th>有效 Super CoC</th><th>输入缺失</th><th>生成失败</th></tr></thead><tbody>{table}</tbody></table>
<p>团队入口 <code>{escape(receipt['path'])}</code>。<a href="{REF}/work/official-navtrain-autolabel/PUBLISHED.json">发布验收</a></p>
</section>'''


def full_navtest_section():
    identity_path = FULL / 'identity.json'
    if not identity_path.exists():
        return '', ''
    identity = read(identity_path)
    folder = f'{REF}/work/{FULL.name}'
    handover = FULL / 'dlc-handover/submitted.json'
    if handover.exists():
        dispatch = read(handover)
        placement = f"DSW 单卡完成 {dispatch['dsw_committed']:,} 条，其余 {dispatch['remaining']:,} 条分三片通过公共计算池推理。"
        progress = f'<a href="{folder}/dlc-handover/public-watch-progress.json">公共队列进度</a> · <a href="{folder}/dlc-handover/submitted.json">交接回执</a>'
    else:
        placement = 'DSW 单卡已启动全量推理。'
        progress = f'<a href="{folder}/prediction-progress.json">推理进度</a> · <a href="{folder}/runner.log">运行日志</a>'
    result = FULL / 'ACCEPTED.json'
    if result.exists():
        scores = read(result)
        assert scores['status'] == 'PASS' and scores['seed'] == identity['seed']
        assert scores['predicted'] == identity['scenes']
        content = f'''<div class="metrics"><div class="metric">NAVSIM v1.1 PDMS<strong>{scores['PDMS']:.2f}</strong></div>
<div class="metric">NAVSIM v2.2 ePDMS<strong>{scores['ePDMS']:.2f}</strong></div></div>
<p>{scores['extended_comfort_count']:,} 个场景适用双帧舒适度。<a href="{folder}/ACCEPTED.json">验收回执</a> ·
<a href="{folder}/v1-per-scene.csv">PDMS 逐场景成绩</a> · <a href="{folder}/v2-per-scene.csv">ePDMS 逐场景成绩</a></p>'''
    else:
        content = f'''<p>全量任务已启动，完整得分在推理与两版评分通过覆盖验收后写入。
{progress}</p>'''
    probe = FULL / 'concurrency-check'
    options = ''
    if (probe / 'accepted.json').is_file():
        gpu = read(probe / 'gpu.json')
        mode = read(probe / 'accepted.json')['mode']
        label = {'serial': '串行', 'prefetch': 'CPU 预取下一场景', 'batch2': 'GPU 双样本批处理'}[mode]
        p = gpu['prefetch_parity']
        options = f'''<details><summary>单卡并发校验</summary>
<p>正式运行采用{label}。{p['scenes']} 个配对场景中，串行与预取分别耗时 {gpu['serial_seconds']:.2f} 和 {gpu['prefetch_seconds']:.2f} 秒。{p['identical_trajectories']} 条预取轨迹与串行逐元素相同。</p>
<p><a href="{folder}/concurrency-check/gpu.json">GPU 试验记录</a> · <a href="{folder}/concurrency-check/accepted.json">配置选择</a>'''
        for version in (1, 2):
            source = f'inference-score-parity-v{version}.json'
            if (probe / source).is_file():
                options += f' · <a href="{folder}/concurrency-check/{source}">v{version} 推理变更复算</a>'
        options += '</p></details>'
    section = f'''<section id="full-navtest"><h2>Super 全量 NAVTEST 评测</h2>
<p>固定主种子 {identity['seed']}，对 {identity['scenes']:,} 个场景各生成一条规划轨迹。{placement}
两版评分共用预测，ePDMS 在完整切分上计算双帧舒适度。相机映射与小样本验证一致。
<a href="{folder}/manifest.json">场景清单</a> · <a href="{folder}/identity.json">运行身份</a></p>{content}{options}</section>'''
    return '<a href="#full-navtest">全量 NAVTEST</a>', section


def annotation_quality_section():
    folder = FULL / 'annotation-quality'
    base_link = f'{REF}/work/{FULL.name}'
    path = folder / 'automatic.json'
    if not path.is_file():
        partial = FULL / 'dlc-handover/dsw-annotation-audit/automatic.json'
        if not partial.is_file():
            return '', ''
        dsw = read(partial)
        assert dsw['status'] == 'DSW_PARTITION_AUDITED' and dsw['seed'] == 20261121
        partial_link = f'{base_link}/dlc-handover/dsw-annotation-audit'
        pred_checks, log_checks = (dsw['motion_checks'][axis] for axis in ('prediction_motion', 'logged_motion'))
        return '<a href="#navtest-coc">NAVTEST 标注质量</a>', f'''<section id="navtest-coc"><h2>NAVTEST 推理 CoC 质量</h2>
<p>DSW 交接时已归档 {dsw['total']:,} 条推理文本，其中 {dsw['nonempty_text']:,} 条非空，{dsw['with_causal_phrase']:,} 条带可识别的因果措辞。此处为 DSW 交接前已完成场景的阶段性统计。</p>
<p>动作规则检出与预测轨迹冲突 {pred_checks.get('conflict', 0):,} 条、与真实轨迹冲突 {log_checks.get('conflict', 0):,} 条。全量质量统计随公共队列任务完成更新。</p>
<p><a href="{partial_link}/planning-coc.jsonl">DSW 逐场景 CoC</a> · <a href="{partial_link}/motion-audit.csv">逐场景动作核查</a> · <a href="{partial_link}/automatic.json">阶段性统计</a></p></section>'''
    data = read(path)
    assert data['status'] == 'PASS' and (data['seed'], data['total']) == (20261121, 12146)
    link = f'{base_link}/{folder.name}'
    pose_sources = data['logged_pose_sources']
    types = ('agree', 'conflict', 'unresolved')
    rows = []
    for key, name in [('prediction_motion', '模型预测轨迹'), ('logged_motion', '日志真实轨迹')]:
        counts = data['motion_checks'][key]
        rows.append(f'<tr><td>{name}</td>' + ''.join(f'<td>{counts.get(kind, 0):,}</td>' for kind in types) + '</tr>')
    manual = folder / 'visual-results.json'
    visual = '<p>视觉复核样本已固定，逐条结果待收录。</p>'
    if manual.is_file():
        judgments = read(manual)
        counts = judgments['counts']
        cohort = {row['token']: row for row in read(folder / 'visual-review-cohort.json')}
        review = []
        for item in judgments['decisions']:
            token = item['token']
            frames = escape(cohort[token]['frames'], quote=True)
            review.append(f'<tr><td><a href="{link}/{frames}"><code>{token}</code></a></td><td>{escape(item["decision_zh"])}</td>'
                          f'<td style="text-align:left">{escape(item["evidence"])}</td></tr>')
        visual = f'''<p>分层复核 {len(judgments['decisions'])} 个场景。文字引用的场景事实中，{counts.get('supported', 0)} 个有相机或日志佐证，{counts.get('conflict', 0)} 个有明确反证，{counts.get('insufficient', 0)} 个缺充分证据。样本按动作诊断分层选取，用于识别错误类型。</p>
<p>有一个场景正确描述了左后方来车正接近，预测与实测都在加速，文字要求减速。另一个场景将左弯写成右弯，画面、预测与实测都支持左弯。场景佐证与动作一致性分别报告。</p>
<details><summary>逐场景复核记录</summary><table><thead><tr><th>token</th><th>结论</th><th style="text-align:left">依据</th></tr></thead><tbody>{''.join(review)}</tbody></table></details>'''
    section = f'''<section id="navtest-coc"><h2>NAVTEST 推理 CoC 质量</h2>
<p>{data['total']:,} 条主种子轨迹保存了逐样本文本，{data['nonempty_text']:,} 条文本非空，{data['with_causal_phrase']:,} 条包含可识别的因果措辞。规则识别了 {data['with_recognized_action']:,} 条明确的转向或速度动作。</p>
<table><thead><tr><th>对照</th><th>动作一致</th><th>动作冲突</th><th>未判定</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>动作检查用前 4 秒的方向和速度变化，真实轨迹可用 {data['logged_4s_available']:,} 条，其中 {pose_sources.get('nuplan_pose', 0):,} 条从 nuPlan 原始实测位姿补齐，{pose_sources.get('missing', 0):,} 条缺失已登记。速度动作基于窗口净变化。因果理由另用画面和原始日志复核，分层样本用于定位错误类型。</p>{visual}
<p><a href="{link}/planning-coc.jsonl">逐场景 CoC</a> · <a href="{link}/motion-audit.csv">动作核查</a> · <a href="{link}/missing-logged-4s.json">真实轨迹缺失清单</a> · <a href="{link}/visual-review-cohort.json">视觉复核清单</a> · <a href="{link}/review-log-evidence.json">复核日志摘录</a> · <a href="{REF}/code/navtest_coc_quality.py">标注核查程序</a></p></section>'''
    return '<a href="#navtest-coc">NAVTEST 标注质量</a>', section


def sft_section():
    folder = TASK / 'work/sft'
    pair = folder / 'accepted.json'
    study = folder / 'records/study.json'
    if not pair.is_file() or not study.is_file():
        return '', ''
    result, run = read(pair), read(study)
    assert (result['status'], result['seed'], result['scenes']) == ('PASS', 20261121, 12146)
    link = f'{REF}/work/sft'
    test_link = f'{link}/evaluations/{result["name"]}'
    terms = []
    for metric in ('PDMS', 'ePDMS'):
        r = result['metrics'][metric]
        terms.append(f'<tr><td>{metric}</td><td>{r["baseline"]:.2f}</td><td>{r["sft"]:.2f}</td>'
                     f'<td>{r["difference"]:+.2f}</td><td><a href="{test_link}/paired-{metric}.csv">逐场景</a></td></tr>')
    cost_path = folder / 'records/training-cost.json'
    training_cost = '<p>每个实际训练阶段遍历 85,699 个有实测未来轨迹的 TRAIN 场景。</p>'
    if cost_path.is_file():
        cost = read(cost_path)
        assert cost['status'] == 'PASS'
        cost_rows = []
        for stage, label in (('vlm', 'Stage 1 VLM'), ('expert', 'Stage 2 动作专家')):
            row = cost['stages'][stage]
            minutes, seconds = divmod(round(row['elapsed_seconds']), 60)
            hours, minutes = divmod(minutes, 60)
            cost_rows.append(f'<tr><th scope="row">{label}</th><td>{row["unique_train_scenes"]:,}</td>'
                             f'<td>{row["optimizer_steps"]:,}</td><td>{row["cards"]}</td>'
                             f'<td>{hours} 小时 {minutes} 分 {seconds} 秒</td><td>{row["card_hours"]:.2f}</td></tr>')
        training_cost = f'''<h3 id="super-sft-training-cost">两阶段训练数据量与卡时</h3>
<p>两个阶段分别完整遍历同一批 {cost['unique_train_scenes']:,} 个有实测未来轨迹的 TRAIN 场景，各训练 1 epoch。累计场景遍历 {cost['total_scene_visits']:,} 次，正式训练共占用 <strong>{cost['total_card_hours']:.2f} PPU 卡时</strong>。</p>
<table><thead><tr><th>训练阶段</th><th>唯一场景数</th><th>优化器步数</th><th>PPU-ZW810E 卡数</th><th>用时</th><th>PPU 卡时</th></tr></thead><tbody>{''.join(cost_rows)}</tbody></table>
<p>场景数按 token 去重，各阶段另有 {cost['stages']['vlm']['distributed_padding']} 次分布式补齐。卡时按 DLC 正式训练进程的起止时间乘以分配卡数计算，覆盖初始化、训练和检查点写盘。TUNE 选模和最终 NAVTEST 由独立评测任务执行。 <a href="{link}/records/training-cost.json">训练卡时核算回执</a></p>'''
    selection_tables = []
    pipeline_rows = []
    for stage, stage_label in (('vlm', 'Stage 1 VLM'), ('expert', 'Stage 2 动作专家')):
        name = run.get(stage)
        if not name:
            continue
        selection = read(folder / name / 'selection.json')
        winner = selection['selected']['gate']
        rows = []
        for row in selection['candidates']:
            if stage == 'expert':
                pipeline_rows.append((f'TUNE · {row["epoch_fraction"]:.2f} epoch', read(Path(row['TUNE']) / 'accepted.json')))
            status = '入选' if row['gate'] == winner else ''
            rows.append(f'<tr><td>{row["epoch_fraction"]:.2f}</td><td>{row["unique_scenes"]:,}</td>'
                        f'<td>{row["PDMS"]:.2f}</td><td>{row["ePDMS"]:.2f}</td><td>{status}</td></tr>')
        selection_tables.append(f'''<h3>{stage_label}</h3><table><thead><tr><th>检查点（epoch）</th>
<th>累计唯一 TRAIN 场景</th><th>PDMS</th><th>ePDMS</th><th>选模</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p><a href="{link}/{name}/selection.json">TUNE 选模回执</a> · <a href="{link}/{name}/run.json">训练配置</a></p>''')
    if run['vlm']:
        branch = 'Stage 2 使用 Stage 1 在 TUNE 上入选的 VLM。'
    else:
        branch = f'根据 Stage 1 工程验收回退协议，Stage 2 使用发布版 VLM。<a href="{link}/records/stage1-fallback.json">回退证据</a>'
    pipeline_rows.append(('最终 NAVTEST', read(folder / 'evaluations' / result['name'] / 'accepted.json')))
    overlap = []
    for label, receipt in pipeline_rows:
        timing = receipt.get('pipeline')
        if timing is not None:
            overlap.append(f'<tr><th scope="row">{label}</th><td>{timing["scored_before_inference_complete"]:,}</td>'
                           f'<td>{2 * receipt["scenes"]:,}</td></tr>')
    pipeline_table = ('<p>GPU 产生首批轨迹后，CPU 同时开始 PDMS 和 ePDMS 评分。每个场景计两项评分。'
                      '推理任务退出时间包含落盘后的覆盖检查。</p>'
                      '<table><thead><tr><th>评测</th><th>推理任务退出前已评分</th><th>总评分项数</th></tr></thead>'
                      f'<tbody>{"".join(overlap)}</tbody></table>' if overlap else '')
    section = f'''<section id="super-sft"><h2>NAVTRAIN 轨迹 SFT</h2>
<p>{branch}在 NAVTEST 以主种子 {result['seed']} 对 {result['scenes']:,} 个场景做一对一比较。</p>
<table><thead><tr><th>指标</th><th>发布权重</th><th>SFT</th><th>配对均值差</th><th>证据</th></tr></thead><tbody>{''.join(terms)}</tbody></table>
{training_cost}
<p>TUNE 的 17,475 个场景用于 ePDMS 优先的选模，随后对入选模型做 NAVTEST 评测。</p>
<p>TUNE 的 41 个场景因时间同步抖动需要补足 1.5 秒位姿窗。用同一日志内更早的实测自车位姿插值，保留四个历史相机帧和场景清单。<a href="{link}/tune-recovered-history.json">实测位姿补查清单</a></p>
<details open><summary>TUNE 四档检查点</summary>{''.join(selection_tables)}</details>
{pipeline_table}
<p><a href="{link}/input-accepted.json">数据清单回执</a> · <a href="{link}/records/software.json">软件和源码版本</a> ·
<a href="{link}/records/study.json">分支与队列身份</a> · <a href="{link}/accepted.json">配对验收</a></p></section>'''
    return '<a href="#super-sft">NAVTRAIN SFT</a>', section


def official_autolabel_section():
    folder = TASK / 'work/navtest-official-autolabel'
    receipt = folder / 'review-accepted.json'
    if not receipt.is_file():
        return '', ''
    study = read(receipt)
    assert study['status'] == 'PASS'
    group_names = {'failed': '规划失败', 'successful': '规划成功', 'intermediate': '其余规划'}
    gate_names = {'clear': '证据一致', 'uncertain': '关键依据待复核', 'critical_motion': '关键动作错误',
                  'critical_scene': '关键事实错误', 'critical_both': '关键动作及事实错误'}
    core, stress, total = (study[f'{key}_review'] for key in ('stratified', 'stress', 'all'))
    generation = study['generation']
    link = f'{REF}/work/{folder.name}'
    archive = study.get('complete_review_archive')
    completeness = (f"<p>全部 {total['count']:,} 条已逐条判读，平均 {total['mean']:.1f} 分，"
                    f"{total['eligible']:,} 条达到建议入库门槛。"
                    f'<a href="{link}/{archive["path"]}">逐样本规划轨迹、两类 CoC 与判读 JSONL</a></p>' if archive else '')
    evidence_file = 'review-evidence-full.json' if archive else 'review-evidence.json'
    group_scope = 'all' if archive else 'stratified'
    groups = []
    for key, value in study[f'{group_scope}_by_planning_group'].items():
        groups.append(f'<tr><th scope="row">{group_names[key]}</th><td>{study["generated_groups"][key]:,}</td>'
                      f'<td>{value["count"]}</td><td>{value["mean"]:.1f}</td><td>{value["eligible"]}</td></tr>')
    fields = []
    field_names = ('关键场景要素', '自车运动分析', '轨迹分析', '因果链')
    for name, count in zip(field_names, study['generation_fields'].values(), strict=True):
        fields.append(f'<tr><th scope="row">{name}</th><td>{count:,}</td></tr>')
    examples = []
    for row in study['rows']:
        token = row['token']
        examples.append(f'<tr><td>{row["audit_id"]:02d}<br><code>{token}</code></td>'
                        f'<td>{group_names[row["performance"]]}</td><td>{row["score"]:.1f}</td>'
                        f'<td>{gate_names[row["gate"]]}</td><td style="text-align:left;width:56%"><p>{escape(row["coc"])}</p>'
                        f'<p>{escape(row["review_evidence"])}</p><a href="{link}/{row["image"]}">相机与轨迹</a> · '
                        f'<a href="{REF}/work/{FULL.name}/predictions/{token}.json">原始规划与 CoC</a> · '
                        f'<a href="{link}/labels/{token}.json">标注原文</a></td></tr>')
    stress_display = f"额外挑选 {stress['count']} 个交互或安全指标挑战样本，平均 {stress['mean']:.1f} 分。" if stress['count'] else ''
    critical = sum(total['gates'].get(k, 0) for k in ('critical_motion', 'critical_scene', 'critical_both'))
    interruption = generation.get('interruption')
    resumed = (f" 首次进程收到 SIGTERM，已从第 {interruption['committed'] + 1} 条续跑至相同截止时间。"
               if interruption else '')
    floor = study['threshold_sensitivity']
    examples_by_id = {row['audit_id']: row for row in study['rows']}
    highlights = []
    for ident, heading in ((35, '原规划偏离，自动标注吻合'), (6, '规划得分高，自动标注仍可写错动作'),
                           (40, '红绿灯事实错误')):
        row = examples_by_id[ident]
        highlights.append(f'<li><strong>{heading}（{row["score"]:.0f} 分）</strong>。{escape(row["review_evidence"])} '
                          f'<a href="{link}/{row["image"]}">图像和轨迹</a></li>')
    official = 'https://github.com/NVlabs/alpamayo2/blob/59776920bbd981f2c989213bba5ee8594e71ed1d/README.md#text-task-notebooks'
    content = f'''<section id="official-autolabel"><h2>NAVTEST 官方 Auto-labeling 质量</h2>
<div class="metrics"><div class="metric">{'本次标注均分' if archive else '分层复核均分'}<strong>{(total if archive else core)['mean']:.1f}/100</strong></div>
<div class="metric">建议训练入库门槛<strong>≥ {study['threshold']}/100</strong></div></div>
<p>DSW 单卡在一小时窗口内实际生成 {generation['labeled']:,} 条非空因果链，尝试 {generation['attempted']:,} 条，标注解析失败 {generation['errors']:,} 条。完成标注的单场景耗时中位数 {study['median_seconds_per_label']:.1f} 秒，计时推理 {generation['seconds']/60:.1f} 分钟。{resumed}</p>
{completeness}<p>复核覆盖 {study['review_logs']} 段日志和 {study['review_sessions']} 个驾驶 session。首轮从已出标的前 {study['audit_pool_size']} 条冻结名单。{core['count']} 条均衡样本平均 {core['mean']:.1f} 分，其中 {core['eligible']} 条达到入库要求。{stress_display}全部复核样本中发现 {critical} 条关键动作或事实错误，{total['gates'].get('uncertain', 0)} 条的关键依据待复核。</p>
<p>入库要求是单条至少 {study['threshold']} 分，关键因果证据清晰，关键动作和场景事实均有依据。存在未证实的红绿灯状态、车辆让行或其他关键因果时转人工复核。训练用途是小模型的离线 CoC 文本监督，轨迹监督使用实测未来。保持同一证据要求，主样本门槛设在 80、85 和 90 分时分别通过 {floor['80']}、{floor['85']} 和 {floor['90']} 条。NAVTEST 分层样本用于质量诊断，均分和通过量受抽样比例影响。</p>
<table><thead><tr><th>原 Super 规划分组</th><th>本次生成</th><th>复核样本</th><th>质量均分</th><th>可入库</th></tr></thead><tbody>{''.join(groups)}</tbody></table>
<ul>{''.join(highlights)}</ul>
<details><summary>标注输入、抽样口径和非空字段</summary>
<p>固定发布版 34B 权重，以 NVIDIA 的 `auto_labeling` 模板、生成和 JSON 解析得到四字段。NAVSIM 适配使用四帧约 2 Hz 图像、六个相机槽与 16 个历史位姿，给入真实未来 64 个 10 Hz 位姿。前长焦槽由 CAM_F0 裁剪。未来复核画面只供审阅。原规划分组依据主种子 20261121 的已归档 ePDMS 和安全项。规划失败组为 ePDMS 低于 55 或触发任一记录的安全指标，成功组为 ePDMS 至少 90 且全部安全指标满分，其余为中间组。每组按左转、右转、停车或减速、直行或提速再分层抽样。</p>
<p>评分满分 100。真实轨迹动作及先后顺序 40 分，场景事实 35 分，因果明确度 20 分，结构可用性 5 分。结构分为 1 分有效 JSON 加每个非空字段 1 分。Super 原规划用于覆盖和诊断，标签分数以真实未来和实景证据为准。</p>
<table><thead><tr><th>官方字段</th><th>非空标签</th></tr></thead><tbody>{''.join(fields)}</tbody></table>
<p>四字段均非空 {study['all_fields_nonempty']:,} 条。<a href="{official}">NVIDIA 官方 Auto-labeling</a> · <a href="{link}/generation.json">单卡推理回执</a> · <a href="{link}/sampling.json">抽样回执</a> · <a href="{link}/input-gaps.json">缺失清单</a></p></details>
<details><summary>逐场景图像、轨迹与标注判读</summary>
<table><thead><tr><th>样本</th><th>规划分组</th><th>得分</th><th>判定</th><th style="text-align:left">因果链与复核依据</th></tr></thead><tbody>{''.join(examples)}</tbody></table>
<p><a href="{link}/review-accepted.json">质量判读</a> · <a href="{link}/{evidence_file}">图像来源与轨迹坐标</a> · <a href="{link}/manifest.json">抽样清单</a> · <a href="{REF}/code/navtest_autolabel.py">生成程序</a> · <a href="{REF}/code/review_navtest_autolabel.py">影像复核程序</a></p></details></section>'''
    return '<a href="#official-autolabel">官方 Auto-labeling</a>', content.replace('`auto_labeling`', '<code>auto_labeling</code>')


def sft_autolabel_section():
    folder = TASK / 'work/navtest-sft-paired'
    receipt = folder / 'review-accepted.json'
    if not receipt.is_file():
        return '', ''
    summary = read(receipt)
    total = summary['overall']
    assert summary['status'] == 'PASS' and total['count'] == 344
    link = f'{REF}/work/{folder.name}'
    original = f'{REF}/work/navtest-official-autolabel'
    cause_path = folder / 'root-cause/summary.json'
    cause_section = ''
    if cause_path.is_file():
        cause = read(cause_path)
        probes = cause['rows']
        rows = []
        for row in probes:
            a, b, c = (row[name] for name in ('released', 'expert_only', 'sft'))
            rows.append(f'<tr><th>{row["audit_id"]}</th><td>{a["p_first_future_start"]:.2e}</td>'
                        f'<td>{b["p_first_future_start"]:.2e}</td><td>{c["p_first_future_start"]:.2%}</td>'
                        f'<td>{c["first_marker_offset"]}</td><td>{c["marker_emission_sampling_p"]:.1%}</td></tr>')
        equal = sum(row['identical_with_expert_only'] for row in probes)
        masked = sum(row['mask_boundary']['usable'] for row in probes)
        empty_json = sum(row['mask_boundary']['parsed_json'] and row['mask_boundary']['nonnull_fields'] == 0 for row in probes)
        forced = sum(row['force_json_open']['usable'] for row in probes)
        lo, hi = cause['excluded_numeric_range']
        cause_section = f'''<h3 id="sft-auto-label-root-cause">格式失败原因</h3>
<p>训练侧实样的 {cause['supervised_token_count']} 个目标全在轨迹段内，首个目标是轨迹开始标记。官方文本解码屏蔽的数值轨迹 token ID 为 {lo:,}–{hi:,}。轨迹开始标记 ID {cause['tokens']['future_start']:,} 在掩码范围外，Auto-labeling 会将其保留进生成文本。</p>
<p>在固定输入和种子的 {len(probes)} 个定位样本上，仅替换动作专家与发布版生成序列完全一致 {equal} 条。加载 SFT VLM 后，轨迹开始标记出现在第一个或第二个生成位置。首步概率在数值轨迹掩码生效后、采样过滤前计算。最后一列给出实际选中标记时的采样概率，位置以第一个生成 token 为 0。</p>
<table><thead><tr><th>样本</th><th>发布版首步概率</th><th>仅换动作专家</th><th>SFT VLM 首步概率</th><th>SFT 首次出现位置</th><th>选中时的采样概率</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>在最多 {cause['diagnostic_generation_cap']} 个新 token 的小样本诊断中，屏蔽轨迹边界后有 {empty_json}/{len(probes)} 条生成了全空字段的 JSON，可用 CoC 为 {masked}/{len(probes)}。再强制左花括号开头后，可用 CoC 为 {forced}/{len(probes)}。这表明屏蔽边界可以改变输出格式，却没有恢复有效因果链。第四阶段主结果使用原官方解码配置。</p>
<p><a href="{link}/root-cause/summary.json">根因定位与 token 概率</a> · <a href="{link}/root-cause/train-target-mask.json">实际训练标签掩码</a> · <a href="{REF}/code/diagnose_sft_autolabel.py">复现入口</a></p>'''
    names = {'failed': '原规划失败', 'successful': '原规划成功', 'intermediate': '原规划中间组'}
    strata = []
    for key, row in summary['by_baseline_planning_group'].items():
        strata.append(f'<tr><th>{names[key]}</th><td>{row["count"]}</td><td>{row["baseline_mean"]:.2f}</td>'
                      f'<td>{row["sft_mean"]:.2f}</td><td>{row["mean_delta"]:+.2f}</td>'
                      f'<td>{row["baseline_eligible"]} → {row["sft_eligible"]}</td></tr>')
    cases = []
    examples = []
    example_notes = {7: '白色前车接近红灯，实测速度由 7.6 降至 1.23 m/s。',
                     35: '车辆直行约 3 米，在红灯前车后停下。',
                     40: '本车先提速，再为横穿车辆减速。发布版把灯色判成了红灯。'}
    with (folder / 'paired-label-review.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            old, new = row['released_review'], row['sft_review']
            before = escape(row['released_label']['coc']['chain_of_causation'])
            after = (escape(row['sft_label']['coc']['chain_of_causation']) if row['valid_sft_label']
                     else '官方解析失败。三次生成原文归档在逐场景 JSONL。')
            evidence = escape(new['review_evidence'])
            cases.append(f'<tr><td>{row["audit_id"]}<br><code>{row["token"]}</code></td>'
                         f'<td>{old["score"]:.0f} → {new["score"]:.0f}</td>'
                         f'<td style="text-align:left"><p>{before}</p><p>{after}</p><p>{evidence}</p>'
                         f'<a href="{original}/{old["image"]}">画面、实测轨迹与历史规划</a></td></tr>')
            if row['audit_id'] in example_notes and not row['valid_sft_label']:
                excerpt = escape(row['sft_label']['raw_attempts'][0][:120])
                examples.append(f'<li>{example_notes[row["audit_id"]]} SFT 输出片段 <code>{excerpt}</code>。 '
                                f'<a href="{original}/{old["image"]}">画面与轨迹</a></li>')
    diagnostics = summary['format_diagnostics']
    valid_means = total['valid_paired_means']
    valid_comparison = (f'只在 SFT 生成有效标签的同一批场景比较，发布版均分 {valid_means[0]:.2f}，'
                        f'SFT 后端 {valid_means[1]:.2f}。' if valid_means else '本轮无有效 SFT 标签可进行语义评分。')
    info = f'''<section id="sft-auto-label-paired"><h2>第四阶段 · SFT 后端的自动标注复评</h2>
<div class="metrics"><div class="metric">配对平均质量变化<strong>{total['mean_delta']:+.2f} 分</strong></div>
<div class="metric">达到离线 CoC 门槛<strong>{total['sft_eligible']}/{total['count']}</strong></div></div>
<p>原 344 个场景用相同的相机历史、6.4 秒实测未来位姿和采样配置运行官方 Auto-labeling，后端换成两阶段 TUNE 最优权重组合。发布版有效标签 {total['count']} 条，SFT 后端有效标签 {total['sft_valid_labels']} 条，格式失败 {total['sft_format_failures']} 条。格式失败按可用质量 0 分计，均分从 {total['baseline_mean']:.2f} 变为 {total['sft_mean']:.2f}。逐条分数上升 {total['up']} 条，下降 {total['down']} 条，持平 {total['same']} 条。四字段完全相同的标签沿用原判读，{summary['manual_count']} 条变化有效标签复核画面与实测轨迹。</p>
<p>单条至少 {summary['threshold']} 分且关键动作与事实可确认，原版 {total['baseline_eligible']} 条达标，SFT 后端 {total['sft_eligible']} 条达标。其中 {total['newly_eligible']} 条新增达标，{total['no_longer_eligible']} 条降到门槛下。</p>
<p>{valid_comparison}失败场景共 {diagnostics['failed_attempts']:,} 次生成尝试，其中 {diagnostics['attempts_with_future_start']:,} 次的原文出现 <code>&lt;|traj_future_start|&gt;</code>。原文和官方解析错误已逐条保留。</p><ul>{''.join(examples)}</ul>
<table><thead><tr><th>按原规划分组</th><th>场景</th><th>发布版</th><th>SFT</th><th>差值</th><th>达标</th></tr></thead><tbody>{''.join(strata)}</tbody></table>
<p><a href="{link}/paired-label-review.jsonl">两版结构化标注和逐场景判读</a> · <a href="{link}/review-accepted.json">统计回执</a> · <a href="{link}/inference-accepted.json">DLC 生成回执</a> · <a href="{link}/baseline-replay.json">发布版复现核查</a></p>
{cause_section}
<details><summary>逐场景证据</summary><table><thead><tr><th>场景</th><th>发布版 → SFT</th><th>发布版 CoC、SFT CoC 和评语</th></tr></thead><tbody>{''.join(cases)}</tbody></table></details></section>'''
    return '<a href="#sft-auto-label-paired">SFT 自动标注复评</a>', info


def main():
    inputs = read(TASK / 'work/input/summary.json')
    gaps = read(TASK / 'records/missing-future-poses.json')
    coverage = {split: inputs['scene_counts'][split] for split in ('TRAIN', 'TUNE')}
    missing = Counter(item['split'] for item in gaps)
    for split, denominator in coverage.items():
        stats = inputs['input_status'][split]
        assert denominator == sum(stats.values()) and missing[split] == stats.get('missing_future_pose', 0)
    label_files = [p for p in LABEL.glob('rank-00-*.json') if not p.stem.endswith(('-receipt', '-errors'))]
    labels = [row for path in label_files for row in read(path)]
    expected = {row['token'] for row in read(TASK / 'work/smoke-input/manifest.json') if row['status'] == 'ready'}
    fields = ('critical_components_analysis', 'ego_vehicle_motion_analysis', 'trajectory_analysis', 'chain_of_causation')
    assert {row['token'] for row in labels} == expected and len(labels) == len(expected)
    assert all(set(row['coc']) == set(fields) and row['coc']['chain_of_causation'] for row in labels)
    assert all(row['conditioning']['future_trajectory_steps'] == 64 for row in labels)
    counts = Counter(row['split'] for row in labels)
    field_counts = {key: sum(row['coc'][key] is not None for row in labels) for key in fields}
    label_receipt = read(LABEL / 'rank-00-receipt.json')
    assert label_receipt['status'] == 'PASS' and label_receipt['completed'] == len(labels)
    protocol = {v: read(PROBE / f'v{v}-accepted.json') for v in (1, 2)}
    cohort = read(PROBE / 'cohort.json')
    assert all(r['status'] == 'PASS' and r['predicted'] == len(cohort) and r['seed'] == 20261121 for r in protocol.values())
    assert protocol[1]['pairs'] == protocol[2]['pairs']
    scenes = {case['token']: case for case in cohort}
    assert len(scenes) == 12 and len({case['session'] for case in cohort}) == 6
    assert {case['token'] for case in cohort if case['role'] == 'anchor'} == set(protocol[1]['pairs'])
    csv = {}
    drivable = {}
    for version, receipt in protocol.items():
        with Path(receipt['scene_csv']).open() as stream:
            rows = list(DictReader(stream))
        csv[version] = {row['token']: float(row['score']) * 100 for row in rows}
        if version == 1:
            drivable = {row['token']: float(row['drivable_area_compliance']) for row in rows}
        assert csv[version].keys() == scenes.keys()
    coordinate_check = read(TASK / 'records/scorer-coordinate-sanity.json')
    assert {row['token'] for row in coordinate_check} == scenes.keys()
    assert all(row['drivable_area_compliance'] == 1 for row in coordinate_check)
    off_road = sum(drivable[token] == 0 for token in protocol[1]['pairs'])
    timing = median(read(p)['seconds'] for p in (PROBE / 'predictions').glob('*.json'))
    score_rows = ''.join(f'<tr><td><code>{token}</code></td><td>{("左转", "直行", "右转")[scenes[token]["command"]]}</td>'
                         f'<td>{csv[1][token]:.2f}</td><td>{csv[2][token]:.2f}</td></tr>' for token in protocol[1]['pairs'])
    coverage_rows = ''.join(f'<tr><td>{split}</td><td>{total:,}</td><td>{total-missing[split]:,}</td><td>{missing[split]:,}</td></tr>'
                            for split, total in coverage.items())
    completeness = ''.join(f'<tr><td>{name}</td><td>{field_counts[key]}/{len(labels)}</td></tr>' for key, name in zip(
        fields, ('关键场景要素分析', '自车运动分析', '轨迹分析', '因果链'), strict=True))
    example = next(label for label in labels if label['split'] == 'TRAIN')
    example_text = escape(json.dumps(example['coc'], ensure_ascii=False, indent=2))
    label_ref = f'{REF}/work/dsw-label-validated/{label_files[0].name}'
    full_link, full_section = full_navtest_section()
    quality_link, quality_section = annotation_quality_section()
    sft_link, sft_content = sft_section()
    auto_link, auto_content = official_autolabel_section()
    paired_link, paired_content = sft_autolabel_section()
    comparison_link, comparison_content = comparison_section(REF)
    train_labels_link, train_labels_content = training_autolabel_section()
    tune_labels_link, tune_labels_content = tune_autolabel_section()
    archive_link, archive_content = official_navtrain_archive_section()
    report_stage = '第二批实验' if auto_link or sft_link else '第二批第一阶段'
    html = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alpamayo 2 Super · NAVTEST 规划与 CoC 评测</title>
<style>
:root{{color-scheme:light;--ink:#17242f;--muted:#52636d;--rule:#dbe4e3;--teal:#07675e;--paper:#f6f8f6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.7 system-ui,"Noto Sans CJK SC","PingFang SC",sans-serif}}
.layout{{display:grid;grid-template-columns:13rem minmax(0,58rem);gap:2.5rem;max-width:78rem;margin:auto;padding:3rem 2rem}}
nav{{position:sticky;top:2rem;align-self:start;border-right:1px solid var(--rule);padding-right:1rem}}nav a{{display:block;padding:0.38rem 0}}a{{color:var(--teal)}}
h1{{font-size:clamp(1.9rem,4vw,3.3rem);line-height:1.15;letter-spacing:-.04em;margin:.6rem 0 1rem}}h2{{font-size:1.48rem;margin:0 0 .6rem}}p{{margin:.45rem 0 1rem}}
header{{padding:1.7rem 1.8rem .9rem;background:#e4f0ec;border:1px solid #c3dbd1;border-radius:1.05rem}}header p,.muted{{color:var(--muted)}}
section{{margin-top:1.2rem;background:white;border:1px solid var(--rule);border-radius:1rem;padding:1.5rem 1.8rem;scroll-margin-top:1.4rem}}
.metrics{{display:grid;gap:.7rem;grid-template-columns:repeat(2,minmax(0,1fr));margin:1rem 0}}.metric{{border:1px solid var(--rule);border-radius:.7rem;padding:.7rem 1rem}}.metric strong{{display:block;color:var(--teal);font-size:2.4rem;line-height:1.2;font-variant-numeric:tabular-nums}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{border-bottom:1px solid var(--rule);padding:.55rem .6rem;text-align:center}}th{{background:#edf3f1}}summary{{cursor:pointer;color:var(--teal);padding:.35rem 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7f6;padding:.85rem;border-radius:.5rem;font-size:.83rem}}
@media(max-width:760px){{.layout{{display:block;padding:1rem}}nav{{position:static;border:0;display:flex;flex-wrap:wrap;gap:.75rem;margin-bottom:.7rem}}section,header{{padding:1rem}}}}
</style></head><body><div class="layout"><nav aria-label="报告目录">
{archive_link}{train_labels_link}{tune_labels_link}{sft_link}{auto_link}{paired_link}{comparison_link}{full_link}{quality_link}<a href="#result">小样本规划成绩</a><a href="#data">训练侧输入</a><a href="#labels">CoC 单卡验证</a><a href="#assets">历史资产</a><a href="#sources">复核入口</a>
</nav><main><header><div class="muted">LoopVLA / {report_stage}</div><h1>Alpamayo 2 Super<br>NAVTEST 规划与 CoC 评测</h1>
<p>使用团队现有的 34B 权重执行主种子 NAVTEST 规划评测和推理 CoC 核查。报告同时收录此前的单卡运行检查与真实未来位姿输入审计。</p></header>
{archive_content}{train_labels_content}{tune_labels_content}{sft_content}{auto_content}{paired_content}{comparison_content}{full_section}{quality_section}<section id="result"><h2>Super 小样本规划成绩</h2><div class="metrics"><div class="metric">NAVSIM v1.1 PDMS<strong>{protocol[1]['anchor_score']:.2f}</strong></div>
<div class="metric">NAVSIM v2.2 ePDMS<strong>{protocol[2]['anchor_score']:.2f}</strong></div></div>
<p>得分按 0–100 计。固定 NAVTEST 六个采集 session，每个 session 取一对间隔约 0.5 秒的相邻场景。主表对六个后帧取均值，左转、直行、右转各两个。12 个场景均用种子 20261121 生成一条轨迹，v2 六个后帧均计算双帧舒适度。Super 仅接收历史图像、真实自车历史和导航，生成的轨迹按 0.5 至 4.0 秒提取八个路点。单场景生成耗时中位数 {timing:.2f} 秒。样本量只支持单卡诊断。</p>
<table><thead><tr><th>主场景 token</th><th>导航</th><th>PDMS</th><th>ePDMS</th></tr></thead><tbody>{score_rows}</tbody></table>
<p>六个主场景中 {off_road} 个 Super 计划未通过可行驶区域检查。同一评分入口用日志真实轨迹做坐标复核，12 个场景均通过该项检查。<a href="{REF}/records/scorer-coordinate-sanity.json">坐标复核回执</a></p>
<p>输入用四个约 2 Hz 的历史帧。模型前广角槽使用 NAVSIM 的 CAM_F0，所测样本的针孔水平视角估计为 63.7°。前长焦槽取同一相机中心裁剪。横向视野、独立长焦光学和相机帧率与 NVIDIA 样例有差异，本轮只测这一种映射。</p>
</section>
<section id="data"><h2>官方 navtrain 输入覆盖</h2><table><thead><tr><th>切分</th><th>场景总数</th><th>图像和真实轨迹齐备</th><th>缺 6.4 秒真实轨迹</th></tr></thead><tbody>{coverage_rows}
<tr><th>合计</th><th>{sum(coverage.values()):,}</th><th>{sum(coverage.values())-len(gaps):,}</th><th>{len(gaps):,}</th></tr></tbody></table>
<p>本地 TRAIN 与 TUNE 的 token 并集逐条匹配官方 navtrain 清单。原始 NAVSIM 位姿不足时，以相同 LiDAR token 和时间在共享 nuPlan 数据库补查。缺失场景保留在分母，未来轨迹只使用实测位姿。表内“齐备”指输入可用。</p>
<p><a href="{REF}/records/missing-future-poses.json">缺失场景清单</a> · <a href="{REF}/work/input/summary.json">输入覆盖回执</a></p></section>
<section id="labels"><h2>CoC 单卡验证</h2><p>TRAIN {counts['TRAIN']} 条、TUNE {counts['TUNE']} 条，共 {len(labels)} 条生成非空因果链。输入包括真实未来位姿和当前及更早画面。官方 JSON 允许部分分析字段为 null，保留模型原值，逐字段记录非空覆盖。模型有输出时序文字超出 6.4 秒条件的实例，结构通过表明可解析，语义质量仍需人工核查。</p>
<table><thead><tr><th>字段</th><th>非空样本</th></tr></thead><tbody>{completeness}</tbody></table><p>单卡峰值 PyTorch 已分配显存 {label_receipt['peak_allocated_bytes']/2**30:.2f} GiB。原始权重为 BF16，共 15 个分片。</p>
<details><summary>查看一条原始结构化标签</summary><pre>{example_text}</pre></details>
<p><a href="{label_ref}">逐样本标注</a> · <a href="{REF}/records/dsw-raw-schema.json">原始响应样例</a></p></section>
<section id="assets"><h2>团队历史资产</h2><p>团队盘的 <code>/mnt/LLM_weight/alpamayo2</code> 为 Alpamayo 2 Super。核查团队及师兄的资产索引、NAVSIM 共享入口、Alpamayo 项目和相关研究记录，未发现带 Super 权重身份与 NAVSIM 场景覆盖清单的现成标注。NVIDIA 公开演示以自有驾驶数据验证结构化自动标注能力。</p>
<p><a href="https://huggingface.co/nvidia/Alpamayo2-Super">Super 模型卡</a> · <a href="https://developer.nvidia.com/blog/generate-trajectories-reasoning-traces-and-auto-labels-with-nvidia-alpamayo-2-super/">官方技术说明</a> · <a href="{REF}/records/model-identity.json">本地权重身份</a></p></section>
<section id="sources"><h2>复核入口</h2><details open><summary>输入、输出和程序</summary><ul>
<li><a href="{REF}/PLAN.md">任务计划与协议</a> · <a href="{REF}/work/input/manifest.json">全量场景清单</a> · <a href="{REF}/configs/navtrain-official.yaml">官方 navtrain token</a></li>
<li><a href="{REF}/work/dsw-plan-score/cohort.json">固定场景对</a> · <a href="{REF}/work/dsw-plan-score/v1-per-scene.csv">PDMS 逐场景成绩</a> · <a href="{REF}/work/dsw-plan-score/v2-per-scene.csv">ePDMS 逐场景成绩</a></li>
<li><a href="{REF}/code/prepare.py">输入准备</a> · <a href="{REF}/code/annotate.py">标签生成</a> · <a href="{REF}/code/plan_probe.py">轨迹生成</a> · <a href="{REF}/code/score_probe.py">评分程序</a></li></ul></details></section>
</main></div></body></html>'''
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(html)
    print(DEST)


if __name__ == '__main__':
    main()
