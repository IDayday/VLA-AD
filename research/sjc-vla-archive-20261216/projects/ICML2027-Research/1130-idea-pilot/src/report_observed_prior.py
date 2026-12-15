"""Present the drive-disjoint natural confirmation and its matched-budget student."""
from build_motion_report import TASK, ci, detail, fig, h, link, mean, number, para, read, table
from feedback_data import save_json


def observed():
    src="results/natural-observed-prior/"
    q=read(src+"summary.json")["populations"]["all"]
    body=h("过去的车辆跟踪框能带来多少信息")+para(
        "用原 96 个行程校准运动与车体的不确定范围，只使用历史到未来的几何残差。新的确认板在其余合格行程中按原入组规则选 64 景，"
        "追近和横穿各 32 景，来自 33 个完整新行程，最多每行程 3 景。每场有七个原生及重定时候选、十二个固定扰动以及四个另计成本的探测。"
        "教师可见最新时间为决策前 0.5 秒的既有跟踪标注框。比较零探测和四探测时，使用完全相同的先验、时间离散和求解器。"
        "每个行程作为一个统计单位，95% 是开发校准目标。")
    rows=[]
    for k,title in (("A","从过去外推运动"),("B","离线给出未来相对运动")):
        t=q["teacher"][k]
        rows.append([title,f'{t["actual_geometry_in_support"]}/{t["actual_geometry_denominator"]}',
                     str(t["zero"]["labelled_clear"]),str(t["four"]["labelled_clear"]),
                     str(t["four"]["labelled_contact"]),str(t["four"]["true_contacts_among_abstentions"])])
    body+=table(["教师","真实几何轨迹落入范围","零探测证实通过","四探测证实通过","四探测证实接触","拒答内真实接触"],
                rows)
    b=q["teacher"]["B"]
    gain=b["increment"]["paired_coverage_change_cluster_interval"]
    low,high=gain["cluster_percentile_95"]
    body+=para(f'1,216 个目标中有 {q["true_positive"]} 项确实接触指定对象。较强的离线教师在 256 次标准探测后额外得到 9 个正确的通过标签。覆盖率增加 {100*gain["estimate"]:.2f} 个百分点，按行程重采样的 95% 区间为 [{100*low:.2f}, {100*high:.2f}]。'
               '在能看见相对运动脚本和过去跟踪框的条件下，大部分通过标签由已有先验提供。四探测的 529 个通过中，510 个来自真几何落在经验范围内的场景，另 19 个来自范围外的一个场景，碰巧与实际结果一致。全部 110 个接触都发生在范围内，仍然被拒答。'
               '历史恒速点估计能找出 84 个接触，同时误报 132 项、漏报 26 项。'+link("notes/natural-observed-prior.md","历史字段、校准和费用")+
               " · "+link(src+"summary.json","独立确认与阳性分母")+" · "+link("results/natural-risk-panel-confirm64/independent-acceptance.json","1,472 个官方候选评分"))
    body+=fig("natural-retimed-contact.png","自然日志当前相机，以及原生和减速提交经过同一官方跟踪器后的车身净距。",
              "新 64 景里，七条原生及变速候选间唯一出现责任碰撞差异的场景。上图使用真实日志画面和实际执行车身。"
              "在 3.9 秒，原生计划与目标车的分离轴余量为 +0.423 米，温和减速提交的跟踪结果为 −0.0046 米，首次采样相交。"
              "这个接近边界的驾驶个例由两条轨迹逐步重放核实。"+link("results/natural-sparse-student/illustration.json","场景、几何与官方评分"))
    return body


def student():
    src="results/natural-sparse-student/"
    m=read(src+"summary.json")["methods"]
    train=read(src+"training.json")["methods"]
    ctrl=read(src+"posthoc-geometry-baselines.json")["methods"]
    recipe=read("results/independent-review/recomputed.json")["natural"]["results"]["all19"]
    same_prior=read(src+"prior-control-summary.json")
    body=h("相同标注预算，自然驾驶学生能学到什么")+para(
        "直接用旧 96 个真实行程训练同一结构的候选接触预测树，在新 64 景仅用实际相机衍生特征、自车和已生成的候选排序。"
        "这里用的是旧板的宽范围离线教师。开发菜单已经全量回放供验真，下表按训练时可以读取的真值计费。四个探测动作共提供 384 个真实结果，其中 79 个接触。"
        "证书免费提供 267 个正确的无接触标签。对照学生使用相同的四个打分且只看原始标签，或者每个状态随机付费查询四个候选。"
        "所有学生的候选评分与选择先锁，再打开新行程的目标真值。")
    rows=[]
    for k,title,source in (("four","仅四探测","four"),("four_plus_cert","四探测＋已确定标签","four_plus_cert"),
                           ("random_mean","每场随机四问，八次均值","random_0"),("exhaustive","全部逐条监督","exhaustive"),
                           ("medoid","候选几何共识",None),("original","保留 Qwen 原生首条",None)):
        r=m[k]
        rows.append([title,str(train[source]["purchased"]) if source else "0",
                     str(train[source]["labels"]) if source else "—",
                     number(mean(r["within_scene_auc_19"]),4) if "within_scene_auc_19" in r else "—",
                     number(mean(r["brier_19"]),4) if "brier_19" in r else "—",number(mean(r["pdms"])),
                     number(100*mean(r["any_at_fault"]),1)+"%"])
    zero=same_prior["prior_only"]
    rows.insert(1,["四探测＋单凭先验已确定的标签","384",str(same_prior["source"]["source_labels_with_zero_count"]),
                number(mean(zero["auc"]),4),number(mean(zero["brier"]),4),number(mean(zero["pdms"])),
                number(100*mean(zero["at_fault"]),1)+"%"])
    body+=table(["策略","训练可读真值数","训练标签数","场景内排序正确率","风险 Brier ↓","选择的 PDMS","有责扣分率"],
                rows,bold=(2,6))
    delta=m["four_plus_cert"]
    body+=para("场景内排序取一条真实接触和一条通过的候选，给接触候选更高风险计 1，平手计 0.5。只有两类结果都有的 33 个场景、24 个行程能识别这项指标。"
               f'加入证书相对只用原四探测，排序正确率差为 {ci(delta["within_scene_auc_19_minus_four"],4,True)}，对 64 景全体的 Brier 差为 {ci(delta["brier_19_minus_four"],4,True)}。'
               f'单场排序的改善只出现在 {recipe["four_plus_cert_minus_four"]["improved"]} 个场景，其余 {recipe["four_plus_cert_minus_four"]["unchanged"]} 个原样。'
               f'按预计通过概率乘路程选动作时，PDMS 差为 {ci(delta["pdms_minus_four"],2,True)} 点。该学生仍比保留 Qwen 原生首条低 {abs(mean(delta["pdms_minus_original"])):.2f} 点。'
               '因此，同开销的额外标签能改善这个风险学生和同一选动作规则的结果。该规则本身在自然驾驶上仍有很大的改进空间。'+
               link("notes/natural-sparse-student.md","预先固定的训练与比较")+" · "+link(src+"summary.json","全部成对区间")+" · "+link(src+"choices-lock.json","预测锁"))
    control=same_prior["four_conditioned_minus_same_prior"]
    body+=para(f'事后将教师的两种信息来源拆开。267 个额外标签中，207 个用完全相同的宽范围先验和未来相对运动脚本、零次反馈就已确定。真正由四个反馈额外确定的是 {same_prior["source"]["extra_four_beyond_zero"]} 个。'
               f'给对照学生同样的四条实测标签和这 207 个先验标签，PDMS 为 {mean(zero["pdms"]):.2f}。把其余 60 项再给它，成对变化是 {ci(control["pdms"],2,True)} 点。'
               '因此，完整的额外监督相对四探测有帮助，而探测对于这个有脚本先验的学生究竟增加了多少驾驶收益，区间仍包含零。'+
               link(src+"source-prior-only.json","旧板零／四探测逐格互校")+" · "+link(src+"prior-control-summary.json","相同先验学生复算"))
    body+=detail("插值动作的几何捷径与小样本",
                 para(f'事后加入三个无需标签的几何排序器。按终点越靠前风险越高，场景内排序正确率已经达到 {mean(ctrl["forward_endpoint"]["within_scene_auc"]):.4f}。'
                      f'证书学生相对它为 {ci(ctrl["forward_endpoint"]["student_minus_baseline"],4,True)}。'
                      f'独立复算另用等预算四探测的旧行程接触频率，乘各候选的已知插值比例，完全不读取单景图像。这一事后配方基线已达 {mean(recipe["recipe_only"]):.4f}，与证书学生的差为 {ci(recipe["four_plus_cert_minus_recipe"],4,True)}（学生减基线）。'
                      '原生七候选仅一个场景能区分接触和通过。新板的驾驶排序结论主要对应预先确定的混合扰动，仍需让原生模型真实提出彼此有分歧的驾驶备选。'+
                      link(src+"posthoc-geometry-baselines.json","三个不拟合的几何基线")+" · "+link("results/independent-review/recomputed.json","四常数基线独立复算")))
    return body


if __name__=="__main__":
    save_json(TASK/"results/report-observed-prior.json",{"section":observed()+student()})
