"""Render the matched Edge and physical-witness studies directly from their accepted outputs."""
from report_results import ROOT, read, table
from report_full_edge import full_edge_section


def review_state(link):
    verdicts=[]
    for file in sorted((ROOT/'review/harness').glob('dec4-*/native-capture.json')):
        info=read(file)
        if not info.get('eligible') or info.get('synthetic'): continue
        verdicts.append([link(info['pdf_sha256'][:12],str(file.parent.relative_to(ROOT)/'review.json')),
                '首位迭代审稿' if info['phase']=='iteration' else ('全新直接盲审' if info['fresh_first_read'] else '复审'),
                info['recommendation'],'首次阅读' if info['fresh_first_read'] else '同一审稿人复审'])
    return table(['论文版本 SHA-256','评审环节','结论','阅读历史'],verdicts) if verdicts else ''


def december_section(link):
    h='<h3 id="physical-native">认证场景中两条轨迹实际开得怎样</h3>'
    p='runtime/witness-native-replay/all/complete.json';d=read(p)['protocols'];rows=[]
    for v in ('v1','v2'):
        for subset,label in [('certified','运动学证书排除高分最近邻'),('all','全部场景')]:
            r=d[v][subset];rows.append([v+' · '+label,f'{r["scenes"]:,} / {r["recordings"]}',f'{r["R_pp"]:.2f}',f'{r["U_pp"]:.2f}',
                f'{r["R_minus_U_pp"]:+.2f} [{r["ci95"][0]:.2f}, {r["ci95"][1]:.2f}]',' / '.join(map(str,r['native_win_tie_loss']))])
    h+=('<p>每个场景复用先前保存的两组最后一层权重。一组给出靠近高分库动作的可执行轨迹 R，另一组给出比较损失较低的可执行轨迹 U。'
        '两条轨迹和它们的两个最近邻都用原生模拟器重放。测试在确定轨迹、子集和证明后登记，使用 130 个训练录制。'
        'R 的最近邻在两个协议各 2,048 场中全部达到高分带。认证子集内，每一场的候选排序都偏向 R，实际轨迹仍在 v1 的 35 场和 v2 的 25 场出现逆转。</p>')
    h+=table(['协议与子集','场景 / 录制','R 原生分','U 原生分','配对差与 95% 区间','R 胜 / 平 / 负'],rows)
    h+='<figure><img src="witness-native-return.svg" alt="两个原生协议中确定性最近邻与实际轨迹分差的经验累计分布"><figcaption>横轴负值表示低比较损失轨迹真正执行得更好。已认证的候选最近邻在所有场景都按同一顺序排列，实际轨迹仍可逆转。</figcaption></figure>'
    h+='<p>'+link('逐场原生返回',p)+' · '+link('先验登记','research/witness-native-replay.md')+' · '+link('可独立运行的证书、轨迹与校验器 ZIP','results/physical-certificate-artifact/physical-witnesses-and-verifier.zip')+'</p>'
    h+='<h3 id="world-panel">给 Edge 的 64 条轨迹打分</h3>'
    p='runtime/edge-proposal-transfer/pilot-evaluation/confirm/summary.json';d=read(p)['by_bone'];rows=[]
    names={'single-world':'连续单轨模仿','winner':'赢家轨迹回归＋教师软分','set-teacher':'全集回归＋教师软分','set-native':'全集回归＋教师轨迹原生分'}
    for b,bb in [('release','Edge 发布版'),('sft-g2','Edge 微调版 G2')]:
        for m in ('single-world','winner','set-teacher','set-native'):
            x=d[b][m];v=x['v2'];ci=v['recording_ci95'];rows.append([bb,names[m],f'{x["v1"]["mean_pp"]:.2f}',f'{v["mean_pp"]:.2f}',
                     '基准' if m=='single-world' else f'{v["minus_single_pp"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'])
    h+=('<p>固定 5,120 场拟合、1,536 场设计和另外 1,536 场确认，在 22/23 个不同录制上依次提名和确认。每个骨干两种子，各槽输出八个未来位姿。下表是学生在确认录制上的真实运动分；'
        'v2 为单场无跨帧舒适度的版本。同结构全集头把教师软分换成教师槽的原生真分，v2 在发布版下降 7.22 分，G2 下降 6.39 分。仅监督赢家的方案在两个骨干上均由 DESIGN 选中。</p>')
    h+=table(['骨干','学生监督','PDMS','单场 ePDMS','ePDMS 相对同骨干单轨'],rows)
    h+='<p>'+link('全部确认回执与配对区间',p)+' · '+link('模型、采样和训练预算','research/edge-proposal-transfer.md')+' · '+link('修订后的作者 2.1 读出','research/edge-world-selection-correction.md')+'</p>'
    h+=('<p>作者单帧 v2 的舒适度系数为 2.1。对保留的原始 logits 做设备复核后，5,120 场中 7 场换了赢家，v1 的轨迹全部逐位相同。'
        '校正后的公开教师在 FIT 上获得 97.21 PDMS 和 95.61 单场 ePDMS。它的历史训练覆盖部分项目开发录制，因此这里以内部教师资格实验解释。'
        +link('校正后的全量 FIT 教师结果','runtime/edge-world-teacher/author-selection/priority-fit/native-summary.json')+'</p>')
    h+='<details><summary>精确标签替换与反例</summary>'
    h+=('<p>在已训练的非线性动作头周围，用真实雅可比求解局部教师替换。对以 DrivoR 热启的发布版和 G2，按组替换相对同预算统一混合分别只高 0.19、0.06 PDMS，两个录制区间都跨零。'
        '另用 16 次动力学重放估计标签方向时，8 个未用方向只预测对 4 个符号，等级相关 0.024。原确认面板上，发布骨干留出种子比直接选最佳实测探针低 1.76 分。'
        +link('动作雅可比与四组对照','research/edge-tangent-transfer.md')+' · '+link('未用方向的预估和实际值','runtime/edge-adjoint/unseen-secants/fidelity.json')+' · '+link('跨种子与骨干的真实比较','runtime/edge-adjoint/eval-confirm/summary.json')+'</p></details>')
    own='runtime/edge-own-support/evaluation/main/confirm/summary.json'
    if (ROOT/own).is_file():
        d=read(own);rows=[]
        for b,arms in d['result'].items():
            for a,m in arms.items():
                x,ci=m['minus_native-teacher']['joint'];rows.append([b,a,f'{m["v1"]:.2f}',f'{m["v2"]:.2f}',f'{x:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'])
        h+='<h3>同一批学生轨迹上的评分迁移</h3><p>冻结学生的全部生成参数，每臂接收完全相同的64个可执行动作，仅重新拟合价值读出。所有协议执行同一部署选择，每项均为两个种子均值。</p>'
        h+=table(['骨干','评分监督','PDMS','单场 ePDMS','两分均值减教师轨迹原生监督'],rows)+'<p>'+link('冻结提案后的确认回执',own)+'</p>'
    h+=full_edge_section(link)
    h+='<h3 id="native-review">论文与独立评审</h3><p>每份正式审稿只得到相应匿名正文和附录。官方会话固定为 GPT-6.2 Astra、Max，文件权限收窄到匿名页图，禁用网络和项目记忆。每次的冻结值、审稿意见及阅读历史均可复核。</p>'
    h+=review_state(link)
    return h
