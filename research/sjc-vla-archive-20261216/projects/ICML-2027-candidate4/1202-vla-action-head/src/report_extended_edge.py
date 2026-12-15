"""Post-freeze controlled experiments, kept separate from the reviewed manuscript."""
from report_results import ROOT,read,table


def extra_section(link):
    pieces=['<h3 id="edge-latest">论文冻结后的全量动作标注与验证</h3>']
    packed='runtime/edge-scale-support/packed/complete.json';hidden='runtime/edge-scale-support/context/complete.json'
    if (ROOT/packed).is_file():
        p=read(packed);pieces+=['<p>在原 G2 生成器的 '+f'{p["rows"]:,}'+' 个源场景里，分别执行全部 64 条学生轨迹，两个协议各有 4,612,800 个独立原生分。同时对同一完整学生菜单取得软教师分数及动作条件特征。'
            +link('16 分片与全部输入的验证',packed)+' · '+link('独立教师软评分','runtime/edge-scale-support/teacher-complete.json')
            +(' · '+link('逐候选教师状态',hidden) if (ROOT/hidden).is_file() else '')+'</p>']
    sparse='runtime/edge-sparse-support/confirm/complete.json'
    if (ROOT/sparse).is_file():
        s=read(sparse);rows=[]
        labels={'soft-T':'教师轨迹软分','soft-S':'学生轨迹软分','sparse-T-on-T':'教师软分，5,120场混入教师轨迹原生分',
                'sparse-S-on-T':'教师软分，5,120场混入学生轨迹原生分','sparse-S-on-S':'学生软分，5,120场混入学生轨迹原生分'}
        for a,title in labels.items():
            rows.append([title,*[f'{s["protocols"][v]["means"][a]:.3f}' for v in ('v1','v2')]])
        pieces+=['<h4>72,075 场软标签中只给 5,120 场加入原生回报</h4><p>每个条件都训练十二遍完整源数据。三组批次顺序、同一个生成器，在已使用过的 1,536 场确认面板上比较。'
                 '以学生软分为底，额外原生分对 ePDMS 的平均增量为 0.119，区间 [0.007, 0.258]；换成教师软分时相同原生监督的收益接近零。</p>',
                 table(['全源训练目标','确认 PDMS','确认单场 ePDMS'],rows),'<p>'+link('各条件与配对区间',sparse)+' · '+link('各条件相同训练预算的登记','research/edge-sparse-score-supervision.md')+'</p>']
    rows=[]
    for group,primary in [('base','nativeS-softS'),('aux','true-context'),('teacher','nativeT-softT')]:
        top=f'runtime/edge-scale-support/evaluation/{group}';lock=top+'/design/freeze.json'
        if not (ROOT/lock).is_file():continue
        sel=read(lock)
        for m in dict.fromkeys((primary,sel["b_nominee"])):
            if m not in sel["lambda"]:continue
            lam=sel["lambda"][m]; identity=m+'-l'+str(round(lam*2));saved=[]
            for split,v in (('TEST','v1'),('TEST','v2'),('NAVHARD','navhard')):
                q=top+'/'+split+'/'+v+'-verified.json'
                if (ROOT/q).is_file() and identity in read(q)["scores"]:
                    saved.append(link(f'{read(q)["scores"][identity]["value"]:.3f}',q))
                else:saved.append('等待正式回执')
            rows.append([group,link(m,lock),str(lam),*saved])
    if rows:
        pieces+=['<h4>用完整 A 重训评分头的同一模型正式成绩</h4>',
                 '<p>选择器从两个协议预测均值到较小值按系数插值。每种训练条件均在 B 固定一个系数，提交前锁定；这里另保留每组的 B 提名。三项正式指标通过各自同一策略的完整原生评价回执填入。</p>',
                 table(['训练组','冻结评分头','B 选择系数','NAVTEST v1','NAVTEST v2 含 EC','NavHard 双阶段'],rows)]
    nt="runtime/edge-full-support/navtest-refit-followup-v1/complete.json";nh="runtime/edge-full-support/navhard-refit-followup-v1/complete.json"
    if (ROOT/nt).is_file() and (ROOT/nh).is_file():
        t=read(nt)["protocols"];h=read(nh)["per_seed_points"];rows=[]
        for arm,title in (("original","原64候选评分"),("soft-teacher","只重训软教师分数"),("native-student","只训学生动作原生分"),
                          ("teacher-native-soft-mix","教师动作原生分与软分各半"),("native-soft-mix","实际学生原生分与软分各半")):
            vals=[sum(t[v]["by_seed_points"][arm+"-"+str(s)] for s in (271011,271012))/2 for v in ("v1","v2")]
            vals+=[sum(h[arm+"-"+str(s)]["value"] for s in (271011,271012))/2]
            rows.append([title,*[f"{y:.3f}" for y in vals]])
        pieces+=['<h4>对审稿问题的全量补算：同样5,120场，只重训软教师值</h4>',
                 table(['同一生成器与两种子','正式 PDMS','正式含 EC ePDMS','NavHard'],rows),
                 '<p>主混合相较同量纯软监督，正式 PDMS +0.364 [0.253,0.486]，ePDMS +0.098 [−0.00023,0.215]。NavHard −2.935 [−4.122,−1.488]，区间按34个源录制。纯软分重训接近原 NavHard 分数。'
                 +link('同一轨迹在两版 NAVTEST 的回执',nt)+' · '+link('全部225组与34源录制的配对',nh)+'</p>',
                 '<figure><img src="score-refit-transfer.svg" alt="同预算下原生回报混合的单阶段小幅增益和反应式两阶段退化"><figcaption>各臂都从同一冻结生成器出发，在同样 5,120 场上重训。横轴是相对只重训软教师分的差，三个指标分别用各自的分数尺度。线段为原始录制配对 95% 区间。</figcaption></figure>']
    for stage in ('all','native-soft-mix','winner'):
        f=f'runtime/edge-hugsim/proposals-v1/{stage}-native-paired.json'
        if not (ROOT/f).is_file():continue
        h=read(f);rows=[]
        for m,t in h["mean_points"].items():
            rows.append([m,f'{t["hdscore"]/100:.4f}',f'{t["pdms"]/100:.4f}',f'{t["rc"]/100:.4f}'])
        pieces+=['<h4>Edge 新评分头的 HUGSIM 真实零样本闭环</h4>',
                 '<p>436 场、81 个重建在严格控制器下配对。各臂均从同一真实六相机起点出发。HD 为 0 至 1，组件按相同尺度列出。</p>',
                 table(['已全部验收的策略','HD-Score','PDMS','路线完成率'],rows),'<p>'+link('逐场对齐和按重建的配对区间',f)+'</p>']
        break
    hd='runtime/edge-hugsim/proposals-v1/quality-and-route-contributions.json'
    if (ROOT/hd).is_file():
        decomposition=read(hd)['measurements']['native-soft-mix minus expert']
        pieces.append(f'<p>论文主模型相对原生专家的 HD 差中，逐场乘积的对称分解给出路线完成项 {decomposition["route"]["mean_hd_points"]:.2f} 分、episode PDMS 项 {decomposition["quality"]["mean_hd_points"]:.2f} 分。' +link('按81重建的分解及区间',hd)+'</p>')
    first='runtime/edge-hugsim/proposals-v1/first-decision-physical.json'
    if (ROOT/first).is_file():
        f=read(first)
        n=f['max_xy_more_than_one_cm']
        pieces.append(f'<p>同一个正式起点上两个评分头的 VLM 特征共有 {f["identical_initial_vlm_features"]} 场逐位相同。重训后首条轨迹在 {n} 场出现大于 1 厘米的平面差，发生改变的场景内最大位置差的中位数为 {f["median_max_xy_among_changed_m"]:.2f} 米，其余 {f["identical_first_physical_trajectory"]} 场的轨迹逐位相同。其中 1 场即使规划相同，首个加速度和转向速率仍分别相差 0.197 和 0.280。后续轨迹在各自的闭环状态上产生。'+link('完整首决策核对',first)+' · '+link('逐场计划与控制差异','runtime/edge-hugsim/proposals-v1/first-decision-physical.csv')+'</p>')
    pieces+=['<p>'+link('冻结稿后的补充实验 PDF','delivery/post-freeze-evaluations/additional_evaluations.pdf')+' · '
             +link('逐条审稿回应','review/response-dec4.md')+' · '
             +link('可运行的动作头与三个真实输入','delivery/edge-g2-actual-action/README.md')+' · '
             +link('监督公式与同容量对照明细','research/paired-action-score-reproducibility.md')+' · '
             +link('阶段结果与两台 DLC 作业交接','research/phase-handoff-dec4.md')+'</p>']
    return ''.join(pieces)
