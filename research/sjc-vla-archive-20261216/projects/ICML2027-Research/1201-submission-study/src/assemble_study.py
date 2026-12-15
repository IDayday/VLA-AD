"""Prepare the Chinese scientific verdict from fully verified native and replication results."""
from html import escape
import os

from render_study import DEST,link,paragraph,table
from study_common import TASK,load,save


def figure(name,alt,caption):
    path=TASK/"paper/figures"/name
    if not path.is_file():raise FileNotFoundError(path)
    src=escape(os.path.relpath(path,DEST),quote=True)
    return f'<figure><img src="{src}" alt="{escape(alt)}"><figcaption>{escape(caption)}</figcaption></figure>'


def sources(items):
    return paragraph(" · ".join(link(label,path) for label,path in items))


def percentage(value):
    return "无法定义" if value is None else f"{100*value:.1f}%"


def interval(pair,scale=100):
    if pair is None:return "分母为零"
    return f"[{pair[0]*scale:.1f}, {pair[1]*scale:.1f}]"


def section(key,nav,title,body):
    return dict(id=key,nav=nav,title=title,html=body)


def main():
    get=lambda p:load(TASK/p)
    hug=get("results/hug-audit/confirmation/summary.json")
    base=get("results/primary-native-receipts.json")["hug"]
    cross=get("results/cross-acquisition/summary.json")
    progress=get("results/cross-acquisition/progress-sensitivity.json")["floors"]["0.8"]
    pair=get("results/reactive-vla/summary.json")
    engine=get("results/engine-policy-main-summary.json")
    strong=get("results/engine-incremental-formal-summary.json")
    smart=get("results/smart/formal-density12-r3/summary.json")
    native=get("results/native/navtest-locked/student-results.json")
    source=get("results/nuscenes/native-choice-summary.json")
    release=get("results/portable-cross-engine-final.json")
    physical=get("results/certificate-bounds-formal.json")["cases"]
    number=base["paired"]["calls"]["recording"]
    if (hug["true_labels"]!=2736 or number["estimate"]<.10 or number["ci95"][0]<=0
            or len(physical)!=57 or pair["recordings"]!=28 or pair["exact_label_and_winner_errors"]!=0
            or native["cases"]!=504 or engine["valid_cases"]!=24 or strong["errors"]
            or len(smart["source_sha256"])!=24 or release["pending"]):
        raise ValueError("Scientific population or release verification incomplete")
    sections=[]
    sections.append(section("findings","成果与贡献","研究动机与三项贡献",
        paragraph("同一段视觉输入可以产生多个可行计划。训练一个打分器往往要评价每条轨迹，但若要给出“该选哪条”的监督，只需排除所有可能反超的候选。本工作分别求出这两个目标需要的证据，并实测当其他车辆会响应自车动作时，哪些历史结果能够安全复用。")+
        table(["贡献","可以复核的内容"],[
            ["理论","用共享交通布局与动作私有失败建模。给出每例全表与赢家的最短证书、连续几何的上下界，以及一个可实现的构造：逐动作需要 1+W(A−1) 次证明、共享仅需 1 次。"],
            ["方法","开发时可用 GBS 或决策类 EC² 选择下一次测试。确定性的结论来自所有相容假设的一致性。反应式交通使用原生转移的有效输入守卫，检查失败就执行该分支。"],
            ["实验","把同一份完整轨迹重复、同一动作跨交通世界的复用、不同动作间的新增复用、完整几何直接求值与普通缓存分别计费。主板使用冻结后新解码的轨迹与独立仿真真值。"]],long=(1,))+
        sources([("匿名英文稿","paper/build/study.pdf"),("匿名补充材料","delivery/supplement.zip"),
                 ("开封前主要判据","notes/decision-contract.md"),("对照与证明","paper/sections/theory-appendix.tex")])))
    labels={"exhaustive":"全部原生执行","local_optimal":"逐动作 Bayes 最优查询树","fixed":"跨动作固定顺序","gbs":"跨动作 GBS","lookahead":"跨动作前瞻","given_front":"已知前车真框"}
    rows=[]
    for m,label in labels.items():
        r=base["totals"][m]
        rows.append([label,f'{r["calls"]:,}',f'{r["inferred_positive"]:,}',f'{r["operation_s"]:.2f}',
                     f'{r["with_teacher_s"]:.2f}',f'{r["cold_s"]:.2f}'])
    stricter=sum(r["proofs"]["shared_outer"]["table"]["count"]<r["proofs"]["local_inner"]["table"]["count"] for r in physical)
    sections.append(section("confirmed-table","补全仿真反馈","2,736 个原生标签中，哪些仿真可以省",
        paragraph("57 个确认重建覆盖四个数据源、38 条原始录制、456 个数值不同的动作。每个动作执行六种决策后交通干预。原生结果为 964 次失败、1,772 次通过。GBS 用 1,000 次查询推得其余 675 个失败和 1,061 个通过，逐格复核零错误、零拒答。")+
        table(["方法","原生询问","推得的失败数","运行秒","含教师准备秒","再含场景启动秒"],rows,long=(0,))+
        paragraph(f'完整表格的主比较少问 {percentage(number["estimate"])}。按重建重采样的 95% 区间为 {interval(base["paired"]["calls"]["road"]["ci95"])}%，按原始录制为 {interval(number["ci95"])}%。50 个重建改善、5 个持平、2 个变差。只看与本轮开发录制没有交集的 38 个重建，节省 30.5%。GBS 同时是开发验证选出的通用算法。')+
        paragraph(f"对已完成的目标另行求最短证明，允许逐动作对照提前知道整张真值，再选择最少的核查位置。在 {stricter} 个重建上，共享模型的保守上界已低于逐动作在可实现布局上的下界；其中的严格差距无需依赖先验命中。全景几何可读时，直接计算 48 格的热缓存中位用时为 12.4 毫秒，另需 559 毫秒中位建索引时间。")+
        figure("confirmation-efficiency.png","全表查询的逐重建配对值与三种仿真接口的实际调用和用时","左图每条线代表同一个确认重建。右图按原始录制重采样。三项的调用单位分别为原生评分、完整交通模拟和网络前向。")+
        sources([("完整审计与录制区间","results/hug-audit/confirmation/summary.json"),("可实现几何与最短证书","results/certificate-bounds-formal.json"),
                 ("真实相机先验","results/visual-prior/confirmation"),("独立复现整表","results/reproduction-formal.json")])))
    sections.append(section("confirmed-choice","选动作与前进距离","更多候选创造了选择空间，取得赢家的成本因策略而异",
        table(["确认数据","菜单风险有差异的重建","逐动作／跨动作确证赢家","相同 Lazy 策略"],
              [["八条 Qwen",f'{hug["roads_with_heterogeneous_risks"]}/57',"589／595 次","1,004／1,004 次"],
               ["八条 Qwen ＋两条 Alpamayo",f'{cross["risk_varies_within_full_menu"]}/57',
                f'{cross["query_totals"]["local"]}／{cross["query_totals"]["joint"]} 次',"608／599 次"]],long=(0,))+
        paragraph("八候选只在 7/57 个重建上有机会让原生首选少失败。单按四秒进度能猜中 46/57 个严格赢家，零例在不问反馈时已经具备赢家证书。加入两个独立 Alpamayo 样本后，110 个原先所有 Qwen 都失败的“重建×世界”里有 80 个出现可通过选项，分布在 22 个重建。这里逐世界的动作可以不同。若要求每个重建提前选好同一动作，在 342 项干预中，Qwen 首条失败 123 次，开发选定的固定 Alpamayo 槽失败 63 次，完整信息赢家失败 30 次。")+
        paragraph("两家族开发选定的调度使赢家查询数下降 16.0%，按原始录制的 95% 区间为 [−5.1, 32.3]%。在预定 15 个重建分别实发原生询问，跨动作含准备耗时 14.16 秒，逐动作 11.65 秒。")+
        paragraph(f'把可选轨迹限制为至少保留最快方案 80% 的计划进度之后，{progress["roads_with_safety_gain_over_fastest"]}/57 个重建在压力世界下仍可少失败。最快、开发固定顺序、最优三者分别失败 125、108、97 次。最优相比最快平均少前进 0.48 米。相同 Lazy 策略用 {progress["lazy_queries"]["joint"]} 对 {progress["lazy_queries"]["local"]} 次查询，增量为 0.69%。')+
        figure("risk-progress.png","四种最低计划进度要求下的失败率与四秒前进距离","每个重建先限定允许的进度损失，再在同一可行集合内比较动作。横坐标的四个位置是实际测试的门槛。")+
        sources([("两家族逐场风险、预算与区间","results/cross-acquisition/summary.json"),("预设的进度敏感性分析","results/cross-acquisition/progress-sensitivity.json"),
                 ("两个家族 3,420 个原生世界－动作结果","results/nuscenes/cross-hug/confirmation-comparison.json")])))
    c=pair["paired"]["calls"]; tm=pair["paired"]["times"]
    sections.append(section("reactive","会作出响应的交通","把同一条背景轨迹用于另一动作，需要什么证据",
        paragraph("前车改变速度会改变它后方其他车辆的反应。nuPlan 24 条完整录制的 1,008 项资格判定中，盲目复制背景产生 3 个错误，其中一次把未通过误判成通过。原始记录显示该例的其他车辆已与本车接触。核对原生转移参数、激活与近邻顺序的守卫全部判对。")+
        table(["数据和目标","逐动作或强基线","跨动作或代码本方法","如何理解"],
              [["nuPlan，24 行程、1,008 格","341 次完整交通执行，652.35 秒","294 次，620.13 秒","47 次节省集中在 6 段录制。调用减少 13.8%，墙钟减少 4.9%，后者区间跨零。"],
               ["nuPlan，密度分层 12 行程、504 格","逐车增量＋同动作守卫，182 次、178.30 秒","再加跨动作，170 次、181.02 秒","多省的 12 次均来自低密度组。两组高于此密度的记录均无额外源执行节省。"],
               ["SMART，12 行程×2 抽样，4 秒","强有效输入缓存，506 次前向、436.83 秒","末块代码本，481 次、435.82 秒","便宜的轴对齐框已降至 488 次、435.31 秒。两个控制器的碰撞差异都来自同一段录制的两次抽样。"]],long=(0,3))+
        paragraph(f'后续把 28 段原始相机记录与同一时刻的反应式交通对齐，两臂直接寻找真正的 Qwen 赢家。原始十槽对应 {pair["raw_cells"]:,} 项资格，去掉重复控制后为 {pair["unique_control_cells"]:,} 项。独立原生穷举核对每个赢家、每一个已知格、守卫源和接触时刻。逐动作使用 {int(c["within"])} 次原生执行，跨动作使用 {int(c["across"])} 次，节省 {percentage(c["estimate"])}，录制级 95% 区间 {interval(c["ci95"])}%。耗时分别为 {tm["within"]:.2f} 秒和 {tm["across"]:.2f} 秒。')+
        paragraph(f'这 28 段录制中有 {pair["varying_risk"]} 段的十个真实候选风险不同，{pair["original_rescuable"]} 段能让原生首选少失败。全部 27 次额外节省集中在另一段行程，那里的十个动作在六个世界全部失败。唯一能改善首选的行程，两臂各执行一次都找到了赢家。原定 36 段中有 4 段曾用于反应式测试，另有 4 段没有符合初态条件的前车。该配对验证在看到 NAVSIM 汇总后设计，其反应式目标在冻结时尚未读取。')+
        sources([("24 行程原生轨迹与直接对照","results/engine-formal-main-summary.json"),("12 行程增量与密度分层","results/engine-incremental-formal-summary.json"),
                 ("28 行程直接选赢家","results/reactive-vla/summary.json"),("SMART 核验","results/smart/formal-density12-r3/summary.json")])))
    navrows=[]
    for key,label in (("original_rl","原生首条 RL"),("engineering_best_fixed","工程板最强固定槽"),("medoid","几何中心候选"),
                      ("budget2/same_prior_and_paid","同付费、同先验学生"),("budget2/same_context_residual","同场残差学生"),
                      ("full_supervision","完整监督学生"),("oracle","事后菜单上限")):
        navrows.append([label,*[f'{native["menus"][k]["methods"][key]["pdms"]:.3f}' for k in ("6","10")]])
    sections.append(section("downstream","真实模型下游","标签更准确，能否改善实际部署的轨迹选择",
        paragraph("模型权重冻结。改变的是根据候选轨迹、候选间几何和历史自车状态训练的选择器。两名对照学生使用相同的原生付费标签、先验、样本和训练权重。在可迁移的 74,460 个训练候选上，误差在 1 个 PDMS 分以内的比例从 21.4% 升到 95.6%。")+
        table(["确认方法","六个候选","十个候选"],navrows,long=(0,))+
        paragraph("表中是 NAVSIM v1.1 的官方 PDMS 百分制，504 个新锚点、36 条录制，每条候选单独评分。十候选时，残差相对匹配学生提高 0.286 分，95% 区间 [−0.478, 1.161]，相对工程板最强固定槽低 0.594 分。只有 4/504 个场景的候选在责任碰撞分项有差异，替换首条能去掉碰撞扣分的有 2 个。未达到预设的下游改善条件。")+
        paragraph(f'独立 nuScenes 确认板共有 24 段原始相机行程、240 条实际轨迹。{source["counts"]["all_pass"]["numerator"]}/24 段的十条轨迹在八个实际关键帧均无标注框相交。50,820 次矩形检查耗时 56.1 毫秒，另用 56.4 毫秒读取和整理已提取的输入。按独立行程估计，真实候选出现分歧的比例仍允许高达 14.2%。')+
        sources([("NAVSIM 盲选与官方分项","results/native/navtest-locked/student-results.json"),("训练预算及匹配对照","results/native/sparse-dev/budget2.json"),
                 ("nuScenes 真实相机行程","results/nuscenes/native-choice-summary.json")])))
    verdict=dict(status_zh="ICML 2027 匿名投稿材料",headline="一次驾驶仿真能为哪些候选动作提供监督？",
                 summary="在 57 个确认重建中，利用跨候选共享可以少问 30.7% 的原生仿真，仍恢复全部 2,736 个成败结果。把目标改为选对动作时，收益取决于候选是否真正不同，以及评分器能提供多少场景信息。论文给出了这两类监督的最短证明，并在原生驾驶模型和反应式交通中检验其实际边界。",
                 recommended_contribution_type="Application-driven",scientific_verdict="submission_ready",
                 sections=sections,validated_html="")
    save(TASK/"results/study-verdict.json",verdict)


if __name__=="__main__":main()
