"""Read the completed December 3 experiments and the prospective Edge comparisons."""
from report_results import ROOT, read, table
from report_edge_dec4 import december_section


def renewal_section(link):
    teacher = 'runtime/extra_teacher_final_v1/report/complete.json'
    student = read(teacher)
    published = []
    for v in ('v1', 'v2', 'navhard'):
        item = student['protocols'][v]['by_arm'][student['primary_arm']]
        published.append(f"{item['representative_score']['value_pp']:.2f}")
    full = 'results/first-objective-confirmation/complete.json'
    matrix = read(full)['protocols']
    online = 'runtime/lora_vlm_online_eval/gate-s1/complete.json'
    adapted = read(online)['gate']['joint_rank_minus_head_rank']
    gate = 'results/edge-score-expectation/paired-coarsening/complete.json'
    diagnostic = read(gate)
    h = '<h3 id="edge-renewal">换用 Alpamayo 2 Edge 的依据与结果</h3>'
    h += ('<p>公开 DrivoR 在相同的 12,146 场 NAVTEST 上取得 93.13 PDMS 和 89.39 单阶段 ePDMS。'
          f'只在训练期采用它的轨迹，预先指定的 Qwen 单前视学生在两项单阶段及 NavHard 分别得到 {published[0]}、{published[1]}、{published[2]}。'
          '这位教师与项目原开发集有录制重合，学生权重按固定训练种子确定。'
          + link('18 个学生的权重与原生逐场结果', teacher) + ' · '
          + link('教师在 NAVTEST 的原生对照', 'results/extra-teacher-benchmark/v1/complete.json') + '</p>')
    delta = matrix['navhard']['paired']['rank-levels_minus_hard-regression']['by_recording']
    h += (f"<p>第一骨干的 24 个动作头均已通过两阶段计分。等秩监督相对困难对回归的三种子平均差为 {delta['point_difference_pp']:+.2f}，"
          f"按录制重采样的 95% 区间为 [{delta['ci95_bootstrap'][0]:+.2f}, {delta['ci95_bootstrap'][1]:+.2f}]。"
          f"直接用真实图像微调两层 VLM，在完整开发集上比只训等秩头高 {adapted['gain_points']:.3f} 分，低于预先登记的 0.20 继续线。"
          + link('24 个头的完整对照', full) + ' · ' + link('原图在线微调的开发门', online) + '</p>')
    h += ('<p>Edge 对照使用发布权重和同一训练集微调过的 g2 权重。每个场景导出 22 个相机时刻、每帧六个空间区块，以及读取导航和自车历史后的查询。'
          'g2 的训练见过部分内部确认录制，官方发布骨干承担方法主检验。教师替换实验从四组训练场景中分别改用教师轨迹，'
          '最终部署的每个动作头只需要相机、导航和历史状态。比较同样试 16 种混合权重的对手，用独立录制的真实驾驶分决定增益。'
          + link('骨干、输入与逐位验收', 'research/edge-backbone-handoff.md') + ' · '
          + link('行程及训练监督分配', 'research/edge-teacher-transfer.md') + '</p>')
    rows = []
    for key, label in [('release','Edge 发布版'), ('sft-g2','Edge 联合 SFT'), ('recog','ReCogDrive 复验')]:
        path = f'runtime/edge-transfer/{key}-fit/confirm/summary.json'
        if not (ROOT / path).is_file():
            continue
        result = read(path)
        arms = result['comparisons']
        gap = arms['global']
        rows.append([link(label, path), f"{arms['structured']['score_pp']:.2f}", f"{gap['score_pp']:.2f}",
                     f"{gap['structured_minus_pp']:+.2f} [{gap['paired_recording_ci95'][0]:+.2f}, {gap['paired_recording_ci95'][1]:+.2f}]",
                     f"{arms['shuffled']['score_pp']:.2f}", '通过' if result['gate'] else '未通过'])
    if rows:
        h += ('<p>下表每行用 5,120 个场景拟合，1,536 个设计场景决定教师替换规则。表中是另外 1,536 个确认场景、23 个录制上的原生 PDMS；'
              '该队列属于 TRAIN 内部，正式 NAVTEST 另行冻结。</p>')
        h += table(['学生骨干','按组替换','统一混合','配对差与录制区间','打散组别','预登记门'], rows)
    raw = diagnostic['primary']
    h += ('<details><summary>已停止的分项期望实验</summary><p>在 2,048 对真实训练场景上刻意隐藏配对的哪一端，'
          '对相同的 64 条动作分别按真实期望驾驶分和各分项边缘均值的乘积选取。'
          f"后者的平均机会损失为 {raw['v1']['mean_regret_pp']:.4f} PDMS 和 {raw['v2']['mean_regret_pp']:.4f} 单场 ePDMS。"
          '两项均低于事前继续门槛，这条假说已停止。'
          + link('逐对动作与原生分', gate) + '</p></details>')
    return h + december_section(link)
